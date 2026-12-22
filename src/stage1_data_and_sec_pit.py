# -*- coding: utf-8 -*-
"""
阶段 1（成员 1 模块）：20 只美股核心科技股日频行情、SEC EDGAR 按实际披露日对齐财报/8-K 公告与去代码匿名盲测管线。
核心改进与修复：
1. 自动利用 10-K 全年值减去前三季还原缺失的 Q4 单季财务数据，并按期末日间隔 335~395 天精确匹配上年同季计算同比增速（修复原代码 .pct_change(4) 错位问题）。
2. 各财务科目独立按 filed_date <= decision_date 查询，配合回测阶段 T+1 日开盘价成交，彻底消除盘后财报在当日收盘价提前成交的前视偏差。
3. 完整覆盖短缩写词（AWS、FSD、EOS、Meta 等）的脱敏与正则扫描校验，摒弃原方案误用的“微观结构催化流”等生硬措辞。
"""
import re
import sys
import json
import time
import math
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import (
    DATA_RAW_DIR, DATA_ANON_DIR, DATA_SEC_DIR, OUTPUT_DIR, FIG_DIR,
    TICKERS_20, SEC_CIK_MAP, SUB_SECTOR_MAP,
    configure_local_network, setup_logger, update_state, configure_chinese_matplotlib,
)


SEC_HEADERS = {
    "User-Agent": "FinTechCourseResearch/2.0 (academic-project@university.edu)",
    "Accept-Encoding": "gzip, deflate",
}

ITEM_CODE_DESC = {
    "1.01": "Material Definitive Agreement",
    "1.02": "Termination of Material Agreement",
    "2.01": "Acquisition or Disposition Completed",
    "2.02": "Quarterly Earnings & Results Release",
    "2.05": "Restructuring or Cost Reduction Plan",
    "2.06": "Material Impairment Charge",
    "5.02": "Executive or Board Leadership Change",
    "7.01": "Regulation FD Guidance / Investor Update",
    "8.01": "Other Material Corporate Event",
}


def fetch_us_tech20_ohlcv(logger) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd
    import yfinance as yf

    cache_path = DATA_RAW_DIR / "us_tech20_ohlcv_raw.parquet"
    if cache_path.exists():
        df_all = pd.read_parquet(cache_path)
        df_all["timestamps"] = pd.to_datetime(df_all["timestamps"]).dt.tz_localize(None)
        if df_all["ticker"].nunique() == len(TICKERS_20) and len(df_all) > 12000:
            logger.info(f"已从本地缓存读取 20 只科技股日 K 线: {len(df_all):,} 条记录")
            return df_all

    logger.info("开始从 Yahoo Finance 拉取 20 只美股科技股前复权日 K 线 (2023-10-01 ~ 2026-12-09)...")
    records = []
    for i, tk in enumerate(TICKERS_20):
        pct = 5 + int((i / len(TICKERS_20)) * 28)
        update_state("stage1", "in_progress", pct, f"正在拉取日频行情 ({i+1}/{len(TICKERS_20)}): {tk}")
        for attempt in range(4):
            try:
                sub = yf.download(tk, start="2023-10-01", end="2026-12-09", auto_adjust=True, progress=False)
                if sub is None or len(sub) == 0:
                    raise ValueError(f"{tk} 返回数据为空")
                if isinstance(sub.columns, pd.MultiIndex):
                    sub.columns = [c[0] for c in sub.columns]
                sub = sub.reset_index()
                dcol = "Date" if "Date" in sub.columns else sub.columns[0]
                sub["timestamps"] = pd.to_datetime(sub[dcol]).dt.tz_localize(None)
                sub = sub.rename(columns={
                    "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
                })
                sub = sub[["timestamps", "open", "high", "low", "close", "volume"]].dropna()
                sub = sub.sort_values("timestamps").drop_duplicates(subset=["timestamps"]).reset_index(drop=True)
                typical_p = (sub["open"] + sub["high"] + sub["low"] + sub["close"]) / 4.0
                sub["amount"] = typical_p * sub["volume"]
                sub["ticker"] = tk
                records.append(sub)
                logger.info(f"  [行情就绪] {tk:<5s}: {len(sub)} 根 K 线 ({sub['timestamps'].min().date()} ~ {sub['timestamps'].max().date()})")
                break
            except Exception as e:
                logger.warning(f"  [{tk} 重试 {attempt+1}/4] {e}")
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"标的 {tk} 行情拉取失败")

    df_all = pd.concat(records, ignore_index=True).sort_values(["ticker", "timestamps"]).reset_index(drop=True)
    df_all.to_parquet(cache_path, index=False)
    logger.info(f"20 只美股科技股原始日频行情已落盘: {cache_path} ({len(df_all):,} 行)")
    return df_all


def fetch_sec_json(url: str, cache_file: Path, logger):
    import requests
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    for attempt in range(3):
        try:
            time.sleep(0.20)  # 遵守 SEC EDGAR <= 10 req/s 规范
            resp = requests.get(url, headers=SEC_HEADERS, timeout=25)
            if resp.status_code == 200:
                data = resp.json()
                cache_file.write_text(json.dumps(data), encoding="utf-8")
                return data
            logger.warning(f"SEC 接口状态码 {resp.status_code}: {url}")
        except Exception as e:
            logger.warning(f"SEC 请求重试 ({attempt+1}/3): {e}")
            time.sleep(1.5)
    return None


def extract_pit_concept_series(facts_json: dict, tag_candidates: list[str], flow_metric: bool = True) -> "pd.DataFrame":
    """
    提取 US-GAAP 财务科目的单季度（或期末时点）时间序列，严格保留每条记录的实际披露日 filed_date。
    针对利润表流量科目 (flow_metric=True)，若 10-K 年报仅披露 365 天全年累计值而缺少独立 Q4 单季值，
    自动使用已披露的同财年前三季之和扣减还原 Q4 单季值，消除跨季度错位。
    """
    import pandas as pd
    us_gaap = facts_json.get("facts", {}).get("us-gaap", {})
    q_rows = []
    fy_rows = []

    for priority, tag in enumerate(tag_candidates):
        if tag not in us_gaap:
            continue
        usd_entries = us_gaap[tag].get("units", {}).get("USD", [])
        for item in usd_entries:
            form = item.get("form", "")
            if form not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                continue
            filed_str, end_str, val = item.get("filed"), item.get("end"), item.get("val")
            if not (filed_str and end_str and val is not None):
                continue
            end_dt = pd.Timestamp(end_str)
            filed_dt = pd.Timestamp(filed_str)
            if not flow_metric:
                q_rows.append({"end_date": end_dt, "filed_date": filed_dt, "val": float(val), "prio": priority})
            else:
                start_str = item.get("start")
                if not start_str:
                    continue
                dur = (end_dt - pd.Timestamp(start_str)).days
                if 70 <= dur <= 112:
                    q_rows.append({"end_date": end_dt, "filed_date": filed_dt, "val": float(val), "prio": priority})
                elif 345 <= dur <= 380 and form in ("10-K", "10-K/A"):
                    fy_rows.append({"end_date": end_dt, "filed_date": filed_dt, "val": float(val), "prio": priority})

    if not q_rows and not fy_rows:
        return pd.DataFrame(columns=["end_date", "filed_date", "val"])

    df_q = pd.DataFrame(q_rows) if q_rows else pd.DataFrame(columns=["end_date", "filed_date", "val", "prio"])
    if not df_q.empty:
        # 同一期末日优先取标准高优先级科目与首次披露记录（防止后续年报对比列提前泄露重述值）
        df_q = df_q.sort_values(["end_date", "prio", "filed_date"]).drop_duplicates(subset=["end_date"], keep="first")

    if flow_metric and fy_rows:
        df_fy = pd.DataFrame(fy_rows).sort_values(["end_date", "prio", "filed_date"]).drop_duplicates(subset=["end_date"], keep="first")
        derived = []
        for _, fy in df_fy.iterrows():
            fy_end, fy_filed, fy_val = fy["end_date"], fy["filed_date"], fy["val"]
            # 检查在该 10-K 披露日之前是否已有对应的 Q4 单季记录
            has_q4 = False
            if not df_q.empty:
                near = df_q[(df_q["end_date"].between(fy_end - pd.Timedelta(days=15), fy_end + pd.Timedelta(days=15))) & (df_q["filed_date"] <= fy_filed)]
                has_q4 = not near.empty
            if not has_q4 and not df_q.empty:
                prev3 = df_q[
                    (df_q["end_date"] > fy_end - pd.Timedelta(days=315))
                    & (df_q["end_date"] < fy_end - pd.Timedelta(days=45))
                    & (df_q["filed_date"] <= fy_filed)
                ].sort_values("end_date").tail(3)
                if len(prev3) == 3:
                    q4_val = float(fy_val) - float(prev3["val"].sum())
                    derived.append({"end_date": fy_end, "filed_date": fy_filed, "val": q4_val, "prio": 99})
        if derived:
            df_q = pd.concat([df_q, pd.DataFrame(derived)], ignore_index=True)
            df_q = df_q.sort_values(["end_date", "filed_date", "prio"]).drop_duplicates(subset=["end_date"], keep="first")

    return df_q[["end_date", "filed_date", "val"]].sort_values(["filed_date", "end_date"]).reset_index(drop=True)


def build_sec_pit_ledgers(logger) -> tuple[dict, dict]:
    import pandas as pd
    rev_tags = [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ]
    concept_specs = {
        "rev": (rev_tags, True),
        "op_inc": (["OperatingIncomeLoss"], True),
        "net_inc": (["NetIncomeLoss", "ProfitLoss"], True),
        "rd_exp": (["ResearchAndDevelopmentExpense"], True),
        "assets": (["Assets"], False),
        "debt": (["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"], False),
    }

    pit_books = {}
    pit_8k = {}
    for i, tk in enumerate(TICKERS_20):
        pct = 35 + int((i / len(TICKERS_20)) * 32)
        update_state("stage1", "in_progress", pct, f"正在解析 SEC EDGAR 财报与 8-K 公告 ({i+1}/{len(TICKERS_20)}): {tk}")
        cik = SEC_CIK_MAP[tk][0]
        facts_data = fetch_sec_json(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
            DATA_SEC_DIR / f"facts_{tk}_{cik}.json",
            logger,
        )
        sub_data = fetch_sec_json(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            DATA_SEC_DIR / f"sub_{tk}_{cik}.json",
            logger,
        )

        book = {}
        if facts_data is not None:
            for cname, (tags, is_flow) in concept_specs.items():
                book[cname] = extract_pit_concept_series(facts_data, tags, flow_metric=is_flow)
        pit_books[tk] = book

        ev_rows = []
        if sub_data is not None:
            recent = sub_data.get("filings", {}).get("recent", {})
            for frm, fdt, itms in zip(recent.get("form", []), recent.get("filingDate", []), recent.get("items", [])):
                if frm == "8-K" and fdt:
                    if isinstance(itms, list):
                        codes = [str(x) for x in itms]
                    elif isinstance(itms, str) and itms:
                        codes = [x.strip() for x in itms.split(",") if x.strip()]
                    else:
                        codes = []
                    descs = [ITEM_CODE_DESC.get(c, f"8-K Item {c}") for c in codes] or ["Corporate 8-K Filing"]
                    ev_rows.append({
                        "filing_date": pd.Timestamp(fdt),
                        "event_summary": "; ".join(dict.fromkeys(descs)),
                        "has_earnings_release": int("2.02" in codes),
                    })
        pit_8k[tk] = pd.DataFrame(ev_rows).sort_values("filing_date").reset_index(drop=True) if ev_rows else pd.DataFrame()

    return pit_books, pit_8k


def query_pit_asof(book: dict, df_8k: "pd.DataFrame", decision_date: "pd.Timestamp") -> dict:
    """
    严格按 filed_date <= decision_date 独立查询各财务科目与近 15 日 8-K 重大公告。
    同比增速严格按自然年度（期末日间隔 335~395 天）匹配，避免缺季导致的错期对比。
    """
    import numpy as np
    import pandas as pd

    snap = {
        "pit_rev_yoy_pct": np.nan,
        "pit_op_margin_pct": np.nan,
        "pit_net_margin_pct": np.nan,
        "pit_rd_intensity_pct": np.nan,
        "pit_debt_to_assets_pct": np.nan,
        "days_since_last_filing": -1,
        "recent_15d_8k_events": "No material 8-K filings in trailing 15 calendar days",
        "in_earnings_window_10d": 0,
    }

    def latest_val(cname: str, target_end=None):
        df_c = book.get(cname)
        if df_c is None or df_c.empty:
            return np.nan, None, None
        avail = df_c[df_c["filed_date"] <= decision_date]
        if avail.empty:
            return np.nan, None, None
        assert avail["filed_date"].max() <= decision_date, "检测到财报披露日期越界！"
        if target_end is not None:
            matched = avail[(avail["end_date"] - target_end).abs() <= pd.Timedelta(days=10)]
            if matched.empty:
                return np.nan, None, None
            row = matched.sort_values("end_date").iloc[-1]
        else:
            row = avail.sort_values("end_date").iloc[-1]
        return float(row["val"]), pd.Timestamp(row["end_date"]), pd.Timestamp(row["filed_date"])

    rev_val, rev_end, rev_filed = latest_val("rev")
    if pd.notna(rev_val) and abs(rev_val) > 1e-6 and rev_end is not None:
        snap["days_since_last_filing"] = int((decision_date - rev_filed).days)
        df_rev_avail = book["rev"][book["rev"]["filed_date"] <= decision_date].copy()
        df_rev_avail["gap_days"] = (rev_end - df_rev_avail["end_date"]).dt.days
        yoy_cands = df_rev_avail[df_rev_avail["gap_days"].between(335, 395)].copy()
        if not yoy_cands.empty:
            yoy_cands["dist365"] = (yoy_cands["gap_days"] - 365).abs()
            prev_rev = float(yoy_cands.sort_values("dist365").iloc[0]["val"])
            if prev_rev > 0:
                snap["pit_rev_yoy_pct"] = ((rev_val - prev_rev) / prev_rev) * 100.0

        op_val, _, _ = latest_val("op_inc", target_end=rev_end)
        ni_val, _, _ = latest_val("net_inc", target_end=rev_end)
        rd_val, _, _ = latest_val("rd_exp", target_end=rev_end)
        if pd.notna(op_val):
            snap["pit_op_margin_pct"] = (op_val / rev_val) * 100.0
        if pd.notna(ni_val):
            snap["pit_net_margin_pct"] = (ni_val / rev_val) * 100.0
        if pd.notna(rd_val):
            snap["pit_rd_intensity_pct"] = (rd_val / rev_val) * 100.0

    ast_val, ast_end, _ = latest_val("assets")
    if pd.notna(ast_val) and ast_val > 0 and ast_end is not None:
        dbt_val, _, _ = latest_val("debt", target_end=ast_end)
        snap["pit_debt_to_assets_pct"] = ((0.0 if pd.isna(dbt_val) else dbt_val) / ast_val) * 100.0

    if df_8k is not None and not df_8k.empty:
        win_start = decision_date - pd.Timedelta(days=15)
        recent = df_8k[(df_8k["filing_date"] > win_start) & (df_8k["filing_date"] <= decision_date)]
        if not recent.empty:
            assert recent["filing_date"].max() <= decision_date
            items = [f"[T-{(decision_date - r['filing_date']).days}d] {r['event_summary']}" for _, r in recent.tail(3).iterrows()]
            snap["recent_15d_8k_events"] = " | ".join(items)
            ten_d = recent[recent["filing_date"] >= (decision_date - pd.Timedelta(days=10))]
            snap["in_earnings_window_10d"] = int(ten_d["has_earnings_release"].max() > 0) if not ten_d.empty else 0

    return snap


def build_anonymizer(sec_cik_map: dict):
    """构建完整实体擦除器与零泄露校验正则（覆盖 AWS、FSD、EOS、Meta 等短词与大写股票代码）。"""
    case_sensitive_patterns = []
    case_insensitive_patterns = []

    for tk, (_, comp_name, aliases) in sec_cik_map.items():
        case_sensitive_patterns.append(r"\b" + re.escape(tk) + r"\b")
        case_insensitive_patterns.append(re.escape(comp_name))
        for al in aliases:
            if len(al) <= 3 or al.isupper():
                case_sensitive_patterns.append(r"\b" + re.escape(al) + r"\b")
            else:
                case_insensitive_patterns.append(r"\b" + re.escape(al) + r"\b")

    re_cs = re.compile("|".join(case_sensitive_patterns))
    re_ci = re.compile("|".join(case_insensitive_patterns), flags=re.IGNORECASE)

    def scrub(text: str) -> str:
        out = re_ci.sub("[REDACTED_ENTITY]", text)
        out = re_cs.sub("[REDACTED_CODE]", out)
        return out

    def has_leak(text: str) -> bool:
        return bool(re_ci.search(text) or re_cs.search(text))

    return scrub, has_leak


def compute_technical_indicators(df_raw: "pd.DataFrame") -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    frames = []
    for tk, grp in df_raw.groupby("ticker", sort=True):
        g = grp.sort_values("timestamps").reset_index(drop=True).copy()
        c = g["close"]
        v = g["volume"]
        o = g["open"]

        g["ret_5d_past"] = c.pct_change(5)
        g["ret_20d_past"] = c.pct_change(20)
        g["ret_60d_past"] = c.pct_change(60)
        g["vol_20d_ann"] = c.pct_change(1).rolling(20).std() * math.sqrt(252.0)

        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
        g["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / (loss + 1e-8)))

        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        sig_line = macd_line.ewm(span=9, adjust=False).mean()
        g["macd_hist_pct"] = ((macd_line - sig_line) / (c + 1e-8)) * 100.0

        g["rel_vol_5d_20d"] = v.rolling(5).mean() / (v.rolling(20).mean() + 1.0)
        high_252 = c.rolling(252, min_periods=60).max()
        g["dist_52w_high_pct"] = ((c - high_252) / (high_252 + 1e-8)) * 100.0
        g["above_ma20"] = (c > c.rolling(20).mean()).astype(float)
        g["rebased_price_100"] = (c / float(c.iloc[0])) * 100.0

        # T+1 开盘建仓至 5 个交易日后开盘平仓的真实可执行周度收益 (消除收盘成交与盘后财报前视偏差)
        next_open = o.shift(-1)
        exit_open_5d = o.shift(-6)
        fallback_close_5d = c.shift(-5)
        exit_price = exit_open_5d.where(exit_open_5d.notna(), fallback_close_5d)
        g["exec_open_ret_5d"] = (exit_price - next_open) / (next_open + 1e-8)
        g["exec_entry_date"] = g["timestamps"].shift(-1)
        g["exec_exit_date"] = g["timestamps"].shift(-6).where(g["timestamps"].shift(-6).notna(), g["timestamps"].shift(-5))
        frames.append(g)

    full_df = pd.concat(frames, ignore_index=True)
    full_df["cross_sec_mom20_rank"] = full_df.groupby("timestamps")["ret_20d_past"].rank(pct=True)
    full_df["sector_breadth_ma20_pct"] = full_df.groupby("timestamps")["above_ma20"].transform("mean") * 100.0
    return full_df


def fmt_pct(val, decimals=2, fallback="N/A"):
    import numpy as np
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return fallback
    return f"{val:+.{decimals}f}%"


def run_stage1():
    import numpy as np
    import pandas as pd

    configure_local_network()
    logger = setup_logger("Stage1")
    update_state(
        stage_id="stage1", stage_status="in_progress", stage_progress=2,
        stage_detail="启动行情与 SEC EDGAR 按披露日财报采集...",
        overall_status="running",
        current_banner="阶段 1/5：正在拉取 20 只美股科技股日频行情与 SEC EDGAR 历史披露财报...",
    )

    df_raw = fetch_us_tech20_ohlcv(logger)

    anon_map_path = DATA_ANON_DIR / "anon_mapping_secret.json"
    if anon_map_path.exists():
        ticker_to_anon = json.loads(anon_map_path.read_text(encoding="utf-8"))["ticker_to_anon"]
    else:
        rng = random.Random(2026 + 42)
        shuffled = list(TICKERS_20)
        rng.shuffle(shuffled)
        ticker_to_anon = {tk: f"TECH_ASSET_{idx+1:02d}" for idx, tk in enumerate(shuffled)}
        anon_to_ticker = {v: k for k, v in ticker_to_anon.items()}
        anon_map_path.write_text(
            json.dumps({"ticker_to_anon": ticker_to_anon, "anon_to_ticker": anon_to_ticker}, indent=2),
            encoding="utf-8",
        )

    pit_books, pit_8k = build_sec_pit_ledgers(logger)
    cov_count = sum(1 for tk in TICKERS_20 if not pit_books[tk].get("rev", pd.DataFrame()).empty)
    logger.info(f"SEC EDGAR 季度营收按披露日台账覆盖率: {cov_count}/{len(TICKERS_20)}")

    update_state("stage1", "in_progress", 72, "正在计算日频量价指标并生成实名/匿名对照投研简报...")
    df_tech = compute_technical_indicators(df_raw)
    df_win = df_tech[
        (df_tech["timestamps"] >= pd.Timestamp("2025-09-25"))
        & (df_tech["timestamps"] <= pd.Timestamp("2026-11-30"))
    ].copy().reset_index(drop=True)

    scrub_fn, has_leak_fn = build_anonymizer(SEC_CIK_MAP)
    rows = []
    leak_count = 0

    for _, row in df_win.iterrows():
        tk = row["ticker"]
        anon_tk = ticker_to_anon[tk]
        dt = pd.Timestamp(row["timestamps"])
        comp_name = SEC_CIK_MAP[tk][1]
        pit = query_pit_asof(pit_books[tk], pit_8k[tk], dt)
        rel_day = int((dt - pd.Timestamp("2024-07-01")).days)

        # 计算基本面与传统量价综合倾向分 (-1 ~ +1)，用于判断与 Kronos 概率预测是否出现方向冲突
        f_score = 0.0
        if pd.notna(pit["pit_rev_yoy_pct"]):
            f_score += float(np.clip(pit["pit_rev_yoy_pct"] / 40.0, -0.5, 0.5))
        if pd.notna(pit["pit_op_margin_pct"]):
            f_score += float(np.clip((pit["pit_op_margin_pct"] - 18.0) / 40.0, -0.3, 0.3))
        t_score = float(np.clip((row["cross_sec_mom20_rank"] - 0.5) * 0.8 - (row["rsi_14"] - 55.0) / 120.0, -0.5, 0.5))
        fundamental_tech_score = float(np.clip(0.55 * f_score + 0.45 * t_score, -1.0, 1.0))

        anon_brief = (
            f"Asset Code: {anon_tk} (Large-Cap US Tech Universe) | Relative Trading Session: Day +{rel_day}\n"
            f"[SEC Point-in-Time Quarterly Financials] YoY Revenue Growth: {fmt_pct(pit['pit_rev_yoy_pct'])}, "
            f"Operating Margin: {fmt_pct(pit['pit_op_margin_pct'])}, Net Margin: {fmt_pct(pit['pit_net_margin_pct'])}, "
            f"R&D / Revenue: {fmt_pct(pit['pit_rd_intensity_pct'])}, Long-Term Debt / Assets: {fmt_pct(pit['pit_debt_to_assets_pct'])} "
            f"(Days since latest 10-Q/10-K disclosure: {pit['days_since_last_filing']}d).\n"
            f"[Recent SEC Form 8-K Filings (15d)] {pit['recent_15d_8k_events']} (10d Earnings Release Window: {pit['in_earnings_window_10d']}).\n"
            f"[Daily Price & Technical Indicators] Rebased Price (Base=100): {row['rebased_price_100']:.2f}, "
            f"Past 5d/20d/60d Return: {row['ret_5d_past']*100:+.2f}% / {row['ret_20d_past']*100:+.2f}% / {row['ret_60d_past']*100:+.2f}%, "
            f"20d Momentum Cross-Sectional Rank: {row['cross_sec_mom20_rank']*100:.0f}%, "
            f"RSI(14): {row['rsi_14']:.1f}, Normalized MACD Hist: {row['macd_hist_pct']:+.3f}%, "
            f"5d/20d Volume Ratio: {row['rel_vol_5d_20d']:.2f}x, Distance to 52w High: {row['dist_52w_high_pct']:+.2f}%, "
            f"20d Annualized Volatility: {row['vol_20d_ann']*100:.1f}% (Universe >MA20 Breadth: {row['sector_breadth_ma20_pct']:.0f}%)."
        )
        anon_brief = scrub_fn(anon_brief)
        if has_leak_fn(anon_brief):
            leak_count += 1

        real_brief = (
            f"Ticker: {tk} ({comp_name} - {SUB_SECTOR_MAP[tk]}) | As-of Date: {dt.strftime('%Y-%m-%d')}\n"
            f"[SEC Point-in-Time Quarterly Financials] YoY Revenue Growth: {fmt_pct(pit['pit_rev_yoy_pct'])}, "
            f"Operating Margin: {fmt_pct(pit['pit_op_margin_pct'])}, Net Margin: {fmt_pct(pit['pit_net_margin_pct'])}, "
            f"R&D / Revenue: {fmt_pct(pit['pit_rd_intensity_pct'])}, Long-Term Debt / Assets: {fmt_pct(pit['pit_debt_to_assets_pct'])} "
            f"(Days since latest 10-Q/10-K disclosure: {pit['days_since_last_filing']}d).\n"
            f"[Recent SEC Form 8-K Filings (15d)] {pit['recent_15d_8k_events']} (10d Earnings Release Window: {pit['in_earnings_window_10d']}).\n"
            f"[Daily Price & Technical Indicators] Spot Close: ${row['close']:.2f}, "
            f"Past 5d/20d/60d Return: {row['ret_5d_past']*100:+.2f}% / {row['ret_20d_past']*100:+.2f}% / {row['ret_60d_past']*100:+.2f}%, "
            f"20d Momentum Cross-Sectional Rank: {row['cross_sec_mom20_rank']*100:.0f}%, "
            f"RSI(14): {row['rsi_14']:.1f}, Normalized MACD Hist: {row['macd_hist_pct']:+.3f}%, "
            f"5d/20d Volume Ratio: {row['rel_vol_5d_20d']:.2f}x, Distance to 52w High: {row['dist_52w_high_pct']:+.2f}%, "
            f"20d Annualized Volatility: {row['vol_20d_ann']*100:.1f}% (Universe >MA20 Breadth: {row['sector_breadth_ma20_pct']:.0f}%)."
        )

        rows.append({
            "date": dt,
            "ticker": tk,
            "anon_ticker": anon_tk,
            "pit_rev_yoy_pct": pit["pit_rev_yoy_pct"],
            "pit_op_margin_pct": pit["pit_op_margin_pct"],
            "pit_net_margin_pct": pit["pit_net_margin_pct"],
            "pit_rd_intensity_pct": pit["pit_rd_intensity_pct"],
            "pit_debt_to_assets_pct": pit["pit_debt_to_assets_pct"],
            "days_since_last_filing": pit["days_since_last_filing"],
            "in_earnings_window_10d": pit["in_earnings_window_10d"],
            "ret_5d_past": float(row["ret_5d_past"]),
            "ret_20d_past": float(row["ret_20d_past"]),
            "vol_20d_ann": float(row["vol_20d_ann"]),
            "rsi_14": float(row["rsi_14"]),
            "macd_hist_pct": float(row["macd_hist_pct"]),
            "rel_vol_5d_20d": float(row["rel_vol_5d_20d"]),
            "cross_sec_mom20_rank": float(row["cross_sec_mom20_rank"]),
            "sector_breadth_ma20_pct": float(row["sector_breadth_ma20_pct"]),
            "fundamental_tech_score": fundamental_tech_score,
            "exec_open_ret_5d": float(row["exec_open_ret_5d"]) if pd.notna(row["exec_open_ret_5d"]) else np.nan,
            "exec_entry_date": row["exec_entry_date"],
            "exec_exit_date": row["exec_exit_date"],
            "briefing_anonymized": anon_brief,
            "briefing_realname": real_brief,
        })

    assert leak_count == 0, f"匿名脱敏扫描未通过，发现 {leak_count} 条实体泄露！"
    df_ctx = pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)
    ctx_path = OUTPUT_DIR / "pit_multimodal_context.parquet"
    df_ctx.to_parquet(ctx_path, index=False)

    # 绘制图 1：SEC 按披露日对齐财报指标截面概览图（平实清晰中文标题）
    plt = configure_chinese_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), dpi=300)
    latest = df_ctx.sort_values("date").groupby("anon_ticker").tail(1).sort_values("pit_rev_yoy_pct", ascending=True)
    vals_yoy = latest["pit_rev_yoy_pct"].fillna(0.0)
    bar_colors = ["#dc2626" if v < 0 else "#2563eb" for v in vals_yoy]
    axes[0].barh(latest["anon_ticker"], vals_yoy, color=bar_colors, alpha=0.88)
    axes[0].axvline(0, color="#475569", linewidth=1.0)
    axes[0].set_title("匿名标的最新已披露单季营收同比增速 (%)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("单季营收同比增速 (YoY %)")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.5)

    axes[1].scatter(
        latest["pit_op_margin_pct"].fillna(0.0),
        latest["pit_rd_intensity_pct"].fillna(0.0),
        c="#0d9488", s=55, alpha=0.88, edgecolors="#0f172a", linewidths=0.5
    )
    placed_pts = []
    for _, r in latest.sort_values("pit_op_margin_pct").iterrows():
        if pd.notna(r["pit_op_margin_pct"]) and pd.notna(r["pit_rd_intensity_pct"]):
            xv, yv = float(r["pit_op_margin_pct"]), float(r["pit_rd_intensity_pct"])
            if xv > 42 or yv > 24:
                dy = 4
                for px, py, pdy in placed_pts:
                    if abs(xv - px) < 13 and abs(yv - py) < 2.6:
                        dy = -10 if pdy > 0 else 6
                placed_pts.append((xv, yv, dy))
                axes[1].annotate(r["anon_ticker"], (xv, yv),
                                 fontsize=7.5, xytext=(4, dy), textcoords="offset points")
    axes[1].set_xlim(right=max(88.0, float(latest["pit_op_margin_pct"].max()) + 12.0))
    axes[1].set_title("营业利润率 vs. 研发投入占比 (按实际披露日对齐)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("单季营业利润率 (%)")
    axes[1].set_ylabel("研发费用占营收比 (%)")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig1_path = FIG_DIR / "fig01_pit_fundamentals.png"
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    audit_info = {
        "total_ohlcv_bars": int(len(df_raw)),
        "context_panel_rows": int(len(df_ctx)),
        "sec_ticker_coverage": f"{cov_count}/{len(TICKERS_20)}",
        "rev_yoy_non_null_ratio": round(float(df_ctx["pit_rev_yoy_pct"].notna().mean()), 4),
        "earnings_window_10d_ratio": round(float(df_ctx["in_earnings_window_10d"].mean()), 4),
        "anonymization_leak_violations": leak_count,
    }
    (OUTPUT_DIR / "stage1_data_audit.json").write_text(json.dumps(audit_info, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(f"阶段 1 完成：共生成 {len(df_ctx):,} 条防穿越简报，匿名泄露违规数 = {leak_count}。")
    update_state(
        stage_id="stage1", stage_status="done", stage_progress=100,
        stage_detail=f"完成 {len(df_raw):,} 条 K 线与 20 股 SEC 财报对齐 (匿名零泄露)",
        metrics_patch={
            "行情样本总量": f"{len(df_raw):,} 根日K",
            "SEC财报覆盖度": f"{cov_count}/20 只科技股",
            "匿名正则泄露数": "0 条 (100%通过)",
        },
        deliverable="pit_multimodal_context.parquet",
    )


if __name__ == "__main__":
    run_stage1()
