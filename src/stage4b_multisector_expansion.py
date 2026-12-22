# -*- coding: utf-8 -*-
"""
阶段 4B（全员联合大规模全行业扩展实验）：
从单一科技板块（20股）扩展至标普 10 大 GICS 一级行业均衡覆盖的 50 股全市场大盘资产池（每行业 5 只代表性龙头，约 40,000 根日 K 线）：
1. 自动对接 SEC 官方 company_tickers.json 映射 50 家公司 CIK，兼容银行、公用事业、能源、医药、消费、工业等多行业 US-GAAP 财务科目，按实际披露日对齐并完成全实体匿名脱敏审计；
2. 在全市场 10 大行业训练集 (2024.07-2025.09, ~15,500 窗口) 上微调多行业 Kronos 模型，并在 2026.04-2026.11 样本外盲测期对全部 50 股执行 32 路径蒙特卡洛采样；
3. 在全部 33 个调仓周 x 50 只跨行业标的上运行完整系统（分级多角色多空辩论 + 单票<=15% 与单行业<=30% 集中度约束 + CVaR 尾部风控），输出五组全市场对比净值、显著性检验与 10 大行业归因图 (fig07)。
"""
import os
import re
import sys
import json
import time
import math
import random
import sqlite3
import threading
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import (
    VENDOR_KRONOS_DIR, DATA_RAW_DIR, DATA_SEC_DIR, CKPT_DIR, OUTPUT_DIR, FIG_DIR,
    configure_local_network, load_local_api_key, fetch_hf_mirror_repo, setup_logger, update_state, configure_chinese_matplotlib,
)
from src.stage1_data_and_sec_pit import SEC_HEADERS, ITEM_CODE_DESC, fetch_sec_json, extract_pit_concept_series, fmt_pct
from src.stage2_kronos_finetune_mc32 import (
    STAGE2_CFG, patch_kronos_causal_cross_attention, build_causal_windows, fast_mc_sample_paths, summarize_mc_paths,
)
from src.stage4_gemini_debate_and_backtest import (
    resolve_gemini_models, run_unified_backtest, significance_tests,
)

if str(VENDOR_KRONOS_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS_DIR))

# 标普 10 大 GICS 一级行业 x 每行业 5 只代表性美股上市公司 = 50 股均衡全市场池
GICS_10_SECTORS = {
    "信息技术": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL"],
    "通信服务": ["GOOGL", "META", "NFLX", "DIS", "TMUS"],
    "可选消费": ["AMZN", "TSLA", "HD", "MCD", "NKE"],
    "必选消费": ["WMT", "PG", "COST", "KO", "PEP"],
    "金融服务": ["JPM", "BAC", "GS", "V", "MA"],
    "医疗保健": ["LLY", "UNH", "JNJ", "ABBV", "MRK"],
    "工业制造": ["CAT", "GE", "HON", "UNP", "LMT"],
    "传统能源": ["XOM", "CVX", "COP", "EOG", "SLB"],
    "公用事业": ["NEE", "SO", "DUK", "AEP", "EXC"],
    "材料与地产": ["SHW", "APD", "FCX", "PLD", "AMT"],
}

SECTOR_EN_MAP = {
    "信息技术": "Info. Tech",
    "通信服务": "Comm. Svcs",
    "可选消费": "Cons. Disc.",
    "必选消费": "Cons. Staples",
    "金融服务": "Financials",
    "医疗保健": "Health Care",
    "工业制造": "Industrials",
    "传统能源": "Energy",
    "公用事业": "Utilities",
    "材料与地产": "Mat. & REITs",
}

TICKER_TO_SECTOR = {tk: sec for sec, tks in GICS_10_SECTORS.items() for tk in tks}
MS50_TICKERS = [tk for tks in GICS_10_SECTORS.values() for tk in tks]

# 跨行业常见品牌词补充表（配合 SEC 官方公司全称自动脱敏）
EXTRA_BRAND_ALIASES = {
    "AAPL": ["Apple", "iPhone", "MacBook"], "MSFT": ["Microsoft", "Azure", "Windows"],
    "NVDA": ["NVIDIA", "Nvidia", "CUDA", "Blackwell"], "AVGO": ["Broadcom", "VMware"],
    "ORCL": ["Oracle"], "GOOGL": ["Alphabet", "Google", "YouTube"],
    "META": ["Meta Platforms", "Facebook", "Instagram"], "NFLX": ["Netflix"],
    "DIS": ["Disney", "Espn"], "TMUS": ["T-Mobile"],
    "AMZN": ["Amazon", "AWS"], "TSLA": ["Tesla", "Cybertruck"],
    "HD": ["Home Depot"], "MCD": ["McDonald"], "NKE": ["Nike"],
    "WMT": ["Walmart"], "PG": ["Procter", "Gamble"], "COST": ["Costco"],
    "KO": ["Coca-Cola", "Coca Cola"], "PEP": ["PepsiCo", "Pepsi"],
    "JPM": ["JPMorgan", "Chase"], "BAC": ["Bank of America"], "GS": ["Goldman Sachs"],
    "V": ["Visa"], "MA": ["Mastercard"],
    "LLY": ["Eli Lilly", "Lilly", "Zepbound", "Mounjaro"], "UNH": ["UnitedHealth", "Optum"],
    "JNJ": ["Johnson & Johnson", "Janssen"], "ABBV": ["AbbVie", "Humira", "Skyrizi"],
    "MRK": ["Merck", "Keytruda"], "CAT": ["Caterpillar"], "GE": ["GE Aerospace", "General Electric"],
    "HON": ["Honeywell"], "UNP": ["Union Pacific"], "LMT": ["Lockheed Martin", "Lockheed"],
    "XOM": ["Exxon", "ExxonMobil"], "CVX": ["Chevron"], "COP": ["ConocoPhillips"],
    "EOG": ["EOG Resources"], "SLB": ["Schlumberger"],
    "NEE": ["NextEra"], "SO": ["Southern Company"], "DUK": ["Duke Energy"],
    "AEP": ["American Electric"], "EXC": ["Exelon"],
    "SHW": ["Sherwin-Williams", "Sherwin"], "APD": ["Air Products"], "FCX": ["Freeport-McMoRan", "Freeport"],
    "PLD": ["Prologis"], "AMT": ["American Tower"],
}

MS50_CFG = {
    "max_workers": 14,
    "max_retries": 6,
    "cost_bps": 15.0,
    "max_single_weight": 0.15,   # 50股全市场池单票上限收紧至 15%
    "max_sector_weight": 0.30,   # 单一 GICS 一级行业权重上限 30%，防止单一板块拥挤踩踏
    "tail_cvar_limit": -0.070,
    "target_weekly_vol": 0.038,  # 多行业均衡组合周波动率目标 3.8% (~19% 年化波动率)
}


def load_sec_master_cik_map(tickers: list[str], logger) -> dict[str, tuple[str, str]]:
    import requests
    master_cache = DATA_SEC_DIR / "sec_master_company_tickers.json"
    if master_cache.exists():
        raw = json.loads(master_cache.read_text(encoding="utf-8"))
    else:
        resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=20)
        resp.raise_for_status()
        raw = resp.json()
        master_cache.write_text(json.dumps(raw), encoding="utf-8")

    by_tk = {}
    for entry in raw.values():
        t = str(entry.get("ticker", "")).upper().strip()
        cik10 = f"{int(entry['cik_str']):010d}"
        title = str(entry.get("title", "")).strip()
        if t and t not in by_tk:
            by_tk[t] = (cik10, title)

    out = {}
    for tk in tickers:
        key_lookup = tk.replace(".", "-")
        if tk in by_tk:
            out[tk] = by_tk[tk]
        elif key_lookup in by_tk:
            out[tk] = by_tk[key_lookup]
        else:
            raise RuntimeError(f"SEC company_tickers.json 未找到标的 {tk}")
    logger.info(f"已从 SEC 官方主表精确匹配 {len(out)}/{len(tickers)} 家跨行业上市公司 CIK。")
    return out


def fetch_ms50_ohlcv(logger):
    import pandas as pd
    import yfinance as yf

    cache_path = DATA_RAW_DIR / "us_multisector50_ohlcv_raw.parquet"
    if cache_path.exists():
        df_all = pd.read_parquet(cache_path)
        df_all["timestamps"] = pd.to_datetime(df_all["timestamps"]).dt.tz_localize(None)
        if df_all["ticker"].nunique() == len(MS50_TICKERS) and len(df_all) > 35000:
            logger.info(f"复用 50 股全行业日频行情缓存: {len(df_all):,} 条记录")
            return df_all

    # 优先复用阶段 1 已下载的科技股缓存，仅增量拉取其余跨行业标的
    tech_cache = DATA_RAW_DIR / "us_tech20_ohlcv_raw.parquet"
    cached_frames = []
    done_tks = set()
    if tech_cache.exists():
        df_t20 = pd.read_parquet(tech_cache)
        df_t20["timestamps"] = pd.to_datetime(df_t20["timestamps"]).dt.tz_localize(None)
        sub_overlap = df_t20[df_t20["ticker"].isin(MS50_TICKERS)].copy()
        if not sub_overlap.empty:
            cached_frames.append(sub_overlap)
            done_tks = set(sub_overlap["ticker"].unique())

    missing_tks = [tk for tk in MS50_TICKERS if tk not in done_tks]
    logger.info(f"全市场 50 股池：复用已有 {len(done_tks)} 股，增量拉取 {len(missing_tks)} 只跨行业蓝筹股日 K 线...")

    for i, tk in enumerate(missing_tks):
        pct = 3 + int((i / max(len(missing_tks), 1)) * 12)
        update_state("stage4b", "in_progress", pct, f"拉取 10 大行业行情 ({i+1}/{len(missing_tks)}): {tk} [{TICKER_TO_SECTOR[tk]}]")
        for att in range(4):
            try:
                sub = yf.download(tk, start="2023-10-01", end="2026-12-09", auto_adjust=True, progress=False)
                if sub is None or len(sub) == 0:
                    raise ValueError(f"{tk} 返回空表")
                if isinstance(sub.columns, pd.MultiIndex):
                    sub.columns = [c[0] for c in sub.columns]
                sub = sub.reset_index()
                dcol = "Date" if "Date" in sub.columns else sub.columns[0]
                sub["timestamps"] = pd.to_datetime(sub[dcol]).dt.tz_localize(None)
                sub = sub.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
                sub = sub[["timestamps", "open", "high", "low", "close", "volume"]].dropna()
                sub = sub.sort_values("timestamps").drop_duplicates(subset=["timestamps"]).reset_index(drop=True)
                sub["amount"] = ((sub["open"] + sub["high"] + sub["low"] + sub["close"]) / 4.0) * sub["volume"]
                sub["ticker"] = tk
                cached_frames.append(sub)
                break
            except Exception as e:
                logger.warning(f"  [{tk} 重试 {att+1}/4] {e}")
                time.sleep(1.8 * (att + 1))
        else:
            raise RuntimeError(f"无法拉取跨行业标的 {tk} 行情")

    df_all = pd.concat(cached_frames, ignore_index=True).sort_values(["ticker", "timestamps"]).reset_index(drop=True)
    df_all.to_parquet(cache_path, index=False)
    logger.info(f"10 大行业 50 股日频行情已保存: {len(df_all):,} 根 K 线")
    return df_all


def build_ms50_sec_pit_context(df_raw, cik_map: dict, anon_map: dict, logger):
    import numpy as np
    import pandas as pd
    from src.stage1_data_and_sec_pit import query_pit_asof, compute_technical_indicators

    ctx_cache = OUTPUT_DIR / "multisector50_pit_context.parquet"
    if ctx_cache.exists():
        df_c = pd.read_parquet(ctx_cache)
        df_c["date"] = pd.to_datetime(df_c["date"]).dt.tz_localize(None)
        if df_c["ticker"].nunique() == len(MS50_TICKERS) and len(df_c) > 12000:
            logger.info(f"复用 50 股全行业防穿越财报与匿名简报缓存: {len(df_c):,} 条")
            return df_c

    # 覆盖科技、银行金融、公用事业、油气能源、医疗、制造等全行业 US-GAAP 标准营收与利润标签
    rev_tags = [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "RevenuesNetOfInterestExpense",
        "RegulatedAndUnregulatedOperatingRevenue",
        "ElectricUtilityRevenue",
        "OperatingRevenues",
        "TotalRevenuesAndOtherIncome",
    ]
    op_tags = [
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ]
    concept_specs = {
        "rev": (rev_tags, True),
        "op_inc": (op_tags, True),
        "net_inc": (["NetIncomeLoss", "ProfitLoss"], True),
        "rd_exp": (["ResearchAndDevelopmentExpense"], True),
        "assets": (["Assets"], False),
        "debt": (["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"], False),
    }

    pit_books, pit_8k = {}, {}
    for i, tk in enumerate(MS50_TICKERS):
        pct = 15 + int((i / len(MS50_TICKERS)) * 15)
        update_state("stage4b", "in_progress", pct, f"对齐全行业 SEC 财报与 8-K ({i+1}/{len(MS50_TICKERS)}): {tk} [{TICKER_TO_SECTOR[tk]}]")
        cik, _ = cik_map[tk]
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
                    codes = [str(x) for x in itms] if isinstance(itms, list) else ([x.strip() for x in str(itms).split(",") if x.strip()] if itms else [])
                    descs = [ITEM_CODE_DESC.get(c, f"8-K Item {c}") for c in codes] or ["Corporate 8-K Filing"]
                    ev_rows.append({
                        "filing_date": pd.Timestamp(fdt),
                        "event_summary": "; ".join(dict.fromkeys(descs)),
                        "has_earnings_release": int("2.02" in codes),
                    })
        pit_8k[tk] = pd.DataFrame(ev_rows).sort_values("filing_date").reset_index(drop=True) if ev_rows else pd.DataFrame()

    cov_cnt = sum(1 for tk in MS50_TICKERS if not pit_books[tk].get("rev", pd.DataFrame()).empty)
    logger.info(f"10 大行业 50 股 SEC 季度营收按披露日覆盖率: {cov_cnt}/{len(MS50_TICKERS)}")

    # 构建全行业 50 家公司匿名擦除与校验器
    cs_pats, ci_pats = [], []
    for tk, (_, official_title) in cik_map.items():
        if len(tk) >= 2:
            cs_pats.append(r"\b" + re.escape(tk) + r"\b")
        clean_title = re.sub(r"\b(INC|CORP|CO|LTD|PLC|NEW|DE|THE)\b\.?", "", official_title, flags=re.IGNORECASE).strip(" ,./")
        if len(clean_title) >= 4:
            ci_pats.append(r"\b" + re.escape(clean_title) + r"\b")
        for al in EXTRA_BRAND_ALIASES.get(tk, []):
            if len(al) >= 3:
                if al.isupper():
                    cs_pats.append(r"\b" + re.escape(al) + r"\b")
                else:
                    ci_pats.append(r"\b" + re.escape(al) + r"\b")

    re_cs = re.compile("|".join(cs_pats))
    re_ci = re.compile("|".join(ci_pats), flags=re.IGNORECASE)

    df_tech = compute_technical_indicators(df_raw)
    df_win = df_tech[
        (df_tech["timestamps"] >= pd.Timestamp("2026-03-25"))
        & (df_tech["timestamps"] <= pd.Timestamp("2026-11-30"))
    ].copy().reset_index(drop=True)

    rows = []
    leaks = 0
    for _, row in df_win.iterrows():
        tk = row["ticker"]
        anon_tk = anon_map[tk]
        dt = pd.Timestamp(row["timestamps"])
        pit = query_pit_asof(pit_books[tk], pit_8k[tk], dt)
        rel_day = int((dt - pd.Timestamp("2024-07-01")).days)

        f_sc = 0.0
        if pd.notna(pit["pit_rev_yoy_pct"]):
            f_sc += float(np.clip(pit["pit_rev_yoy_pct"] / 35.0, -0.5, 0.5))
        if pd.notna(pit["pit_op_margin_pct"]):
            f_sc += float(np.clip((pit["pit_op_margin_pct"] - 15.0) / 35.0, -0.3, 0.3))
        t_sc = float(np.clip((row["cross_sec_mom20_rank"] - 0.5) * 0.8 - (row["rsi_14"] - 55.0) / 120.0, -0.5, 0.5))
        ft_score = float(np.clip(0.55 * f_sc + 0.45 * t_sc, -1.0, 1.0))

        # 匿名简报仅披露泛化跨行业资产池与归一化指标，绝不暴露具体子行业龙头身份
        anon_brief = (
            f"Asset Code: {anon_tk} (US Large-Cap Multi-Sector Universe) | Relative Trading Session: Day +{rel_day}\n"
            f"[SEC Point-in-Time Quarterly Financials] YoY Revenue Growth: {fmt_pct(pit['pit_rev_yoy_pct'])}, "
            f"Operating Margin: {fmt_pct(pit['pit_op_margin_pct'])}, Net Margin: {fmt_pct(pit['pit_net_margin_pct'])}, "
            f"Long-Term Debt / Assets: {fmt_pct(pit['pit_debt_to_assets_pct'])} "
            f"(Days since latest 10-Q/10-K disclosure: {pit['days_since_last_filing']}d).\n"
            f"[Recent SEC Form 8-K Filings (15d)] {pit['recent_15d_8k_events']} (10d Earnings Window: {pit['in_earnings_window_10d']}).\n"
            f"[Daily Price & Technical Indicators] Rebased Price (Base=100): {row['rebased_price_100']:.2f}, "
            f"Past 5d/20d/60d Return: {row['ret_5d_past']*100:+.2f}% / {row['ret_20d_past']*100:+.2f}% / {row['ret_60d_past']*100:+.2f}%, "
            f"20d Momentum Cross-Sectional Rank (50-Stock All-Sector): {row['cross_sec_mom20_rank']*100:.0f}%, "
            f"RSI(14): {row['rsi_14']:.1f}, Normalized MACD Hist: {row['macd_hist_pct']:+.3f}%, "
            f"5d/20d Volume Ratio: {row['rel_vol_5d_20d']:.2f}x, Distance to 52w High: {row['dist_52w_high_pct']:+.2f}%, "
            f"20d Annualized Volatility: {row['vol_20d_ann']*100:.1f}% (All-Sector >MA20 Breadth: {row['sector_breadth_ma20_pct']:.0f}%)."
        )
        anon_brief = re_ci.sub("[REDACTED_CORP]", anon_brief)
        anon_brief = re_cs.sub("[REDACTED_CODE]", anon_brief)
        if re_ci.search(anon_brief) or re_cs.search(anon_brief):
            leaks += 1

        rows.append({
            "date": dt,
            "ticker": tk,
            "sector": TICKER_TO_SECTOR[tk],
            "anon_ticker": anon_tk,
            "pit_rev_yoy_pct": pit["pit_rev_yoy_pct"],
            "pit_op_margin_pct": pit["pit_op_margin_pct"],
            "in_earnings_window_10d": pit["in_earnings_window_10d"],
            "ret_20d_past": float(row["ret_20d_past"]),
            "rsi_14": float(row["rsi_14"]),
            "macd_hist_pct": float(row["macd_hist_pct"]),
            "fundamental_tech_score": ft_score,
            "briefing_anonymized": anon_brief,
        })

    assert leaks == 0, f"全行业 50 股匿名扫描检测到 {leaks} 处泄露！"
    df_ctx = pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)
    df_ctx.to_parquet(ctx_cache, index=False)
    return df_ctx


def train_and_sample_ms50_kronos(df_raw, anon_map: dict, logger):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    sig_cache = OUTPUT_DIR / "multisector50_kronos_mc32_rebal.parquet"
    if sig_cache.exists():
        df_s = pd.read_parquet(sig_cache)
        df_s["date"] = pd.to_datetime(df_s["date"]).dt.tz_localize(None)
        df_s["exec_exit_date"] = pd.to_datetime(df_s["exec_exit_date"]).dt.tz_localize(None)
        if len(df_s) >= 1500:
            logger.info(f"复用 50 股全行业微调 Kronos 32路径信号缓存: {len(df_s):,} 条")
            return df_s

    patch_kronos_causal_cross_attention()
    from model import Kronos, KronosTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    splits = build_causal_windows(df_raw, anon_map, STAGE2_CFG)
    logger.info(
        f"全市场 50 股滑动窗口: Train={len(splits['train']['meta']):,}, "
        f"Val={len(splits['val']['meta']):,}, Test={len(splits['test']['meta']):,}"
    )

    ckpt_tok = CKPT_DIR / "kronos_tokenizer_ft"
    if (CKPT_DIR / "weights_manifest.json").exists():
        from src.download_weights import ensure_weights
        ensure_weights(keys=["kronos_tokenizer_ft", "kronos_small_ms50_ft", "NeoQuasar__Kronos-small"])
    local_tok = str(ckpt_tok) if (ckpt_tok / "config.json").exists() else fetch_hf_mirror_repo("NeoQuasar/Kronos-Tokenizer-base", "stage4b", 32)
    local_small = fetch_hf_mirror_repo("NeoQuasar/Kronos-small", "stage4b", 33)
    ckpt_ms50 = CKPT_DIR / "kronos_small_ms50_ft"
    ckpt_ms50.mkdir(parents=True, exist_ok=True)

    tok_m = KronosTokenizer.from_pretrained(local_tok).to(device).eval()

    if not (ckpt_ms50 / "config.json").exists():
        update_state("stage4b", "in_progress", 34, f"正在 {len(splits['train']['meta']):,} 个全行业窗口上微调多行业 Kronos 模型...")
        model_m = Kronos.from_pretrained(local_small).to(device)
        tr_loader = DataLoader(
            TensorDataset(torch.from_numpy(splits["train"]["x_norm"]), torch.from_numpy(splits["train"]["stamp"])),
            batch_size=64, shuffle=True,
        )
        va_loader = DataLoader(
            TensorDataset(torch.from_numpy(splits["val"]["x_norm"]), torch.from_numpy(splits["val"]["stamp"])),
            batch_size=64, shuffle=False,
        )
        pred_len = STAGE2_CFG["pred_len"]

        def eval_vl():
            model_m.eval()
            ls = []
            with torch.no_grad():
                for bx, bs in va_loader:
                    bx, bs = bx.to(device, dtype=torch.float32), bs.to(device, dtype=torch.float32)
                    s1, s2 = tok_m.encode(bx, half=True)
                    tout0, tout1 = s1[:, 1:].contiguous(), s2[:, 1:].contiguous()
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        lg1, lg2 = model_m(s1[:, :-1].contiguous(), s2[:, :-1].contiguous(), bs[:, :-1, :].contiguous(),
                                           use_teacher_forcing=True, s1_targets=tout0)
                        hl, _, _ = model_m.head.compute_loss(
                            lg1[:, -pred_len:, :].contiguous(), lg2[:, -pred_len:, :].contiguous(),
                            tout0[:, -pred_len:].contiguous(), tout1[:, -pred_len:].contiguous(),
                        )
                    ls.append(float(hl.item()))
            return float(np.mean(ls))

        best_vl = eval_vl()
        model_m.save_pretrained(str(ckpt_ms50))
        opt = torch.optim.AdamW(model_m.parameters(), lr=3e-5, weight_decay=0.01)
        ms_epochs = 4
        for ep in range(1, ms_epochs + 1):
            model_m.train()
            for bx, bs in tr_loader:
                bx, bs = bx.to(device, dtype=torch.float32), bs.to(device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    s1, s2 = tok_m.encode(bx, half=True)
                tout0, tout1 = s1[:, 1:].contiguous(), s2[:, 1:].contiguous()
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    lg1, lg2 = model_m(s1[:, :-1].contiguous(), s2[:, :-1].contiguous(), bs[:, :-1, :].contiguous(),
                                       use_teacher_forcing=True, s1_targets=tout0)
                    cl, _, _ = model_m.head.compute_loss(
                        lg1[:, :-pred_len, :].contiguous(), lg2[:, :-pred_len, :].contiguous(),
                        tout0[:, :-pred_len].contiguous(), tout1[:, :-pred_len].contiguous(),
                    )
                    hl, _, _ = model_m.head.compute_loss(
                        lg1[:, -pred_len:, :].contiguous(), lg2[:, -pred_len:, :].contiguous(),
                        tout0[:, -pred_len:].contiguous(), tout1[:, -pred_len:].contiguous(),
                    )
                    loss = 0.8 * hl + 0.2 * cl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_m.parameters(), 2.0)
                opt.step()
            vl = eval_vl()
            logger.info(f"[全行业50股 Kronos 微调 Epoch {ep}/{ms_epochs}] Val Horizon Loss={vl:.5f} (Best={best_vl:.5f})")
            if vl < best_vl:
                best_vl = vl
                model_m.save_pretrained(str(ckpt_ms50))
            update_state("stage4b", "in_progress", 34 + ep * 3, f"10大行业 Kronos 微调 Epoch {ep}/{ms_epochs} (Val={vl:.4f})")

    model_ft = Kronos.from_pretrained(str(ckpt_ms50)).to(device).eval()

    # 提取样本外盲测期全部周频调仓截面的 32 路径蒙特卡洛分布 (33 周 x 50 股 = 1,650 窗口 x 32 路径)
    unique_dts = sorted({m["decision_date"] for m in splits["test"]["meta"]})
    rebal_set = set(unique_dts[::5])
    sel_idx = [i for i, m in enumerate(splits["test"]["meta"]) if m["decision_date"] in rebal_set]
    rebal_split = {
        "x_norm": splits["test"]["x_norm"][sel_idx],
        "stamp": splits["test"]["stamp"][sel_idx],
        "x_mean": splits["test"]["x_mean"][sel_idx],
        "x_std": splits["test"]["x_std"][sel_idx],
        "meta": [splits["test"]["meta"][i] for i in sel_idx],
    }

    cfg_mc = dict(STAGE2_CFG)
    cfg_mc["mc_window_batch"] = 20
    paths = fast_mc_sample_paths(
        tok_m, model_ft, rebal_split, cfg_mc, mc_samples=32,
        device=device, use_amp=use_amp, amp_dtype=amp_dtype,
        progress_cb=lambda d, t: update_state("stage4b", "in_progress", 47 + int(10 * d / t), f"全市场50股 32路径采样 ({d}/{t})"),
    )
    df_sig, _ = summarize_mc_paths(paths, rebal_split["meta"])
    df_sig.to_parquet(sig_cache, index=False)
    del model_ft, tok_m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df_sig


def compute_sector_capped_weights(sub_df, cfg: dict) -> dict[str, float]:
    """
    面向多行业大股票池的机构组合权重分配：
    1. 结合多空辩论置信度、预测收益与 32 路径方差/CVaR 惩罚计算风险收益得分，取前 12 只入选；
    2. 同时施加【单票上限 <= 15%】与【单一 GICS 行业合计上限 <= 30%】双重分散约束；
    3. 叠加组合目标周波动率保护。
    """
    cands = []
    for _, r in sub_df.iterrows():
        if r["risk_flag"] == "TAIL_RISK_VETO" or r["stance"] == "AVOID" or float(r["conviction"]) <= 0.08:
            continue
        blended = 0.60 * float(r["mu_5d"]) + 0.40 * float(r["expected_ret_5d"])
        sig = float(r["conviction"]) * max(0.0, blended + 0.004 * (float(r["p_win_5d"]) - 0.5))
        if sig <= 0.0:
            continue
        sigma = max(float(r["sigma_5d"]), 0.007)
        cvar_ex = max(0.0, abs(min(0.0, float(r["cvar_5pct_5d"]))) - abs(cfg["tail_cvar_limit"]))
        sc = sig / ((sigma ** 2) + 2.5 * (cvar_ex ** 2) + 1e-4)
        if r["risk_flag"] == "ELEVATED_VOL":
            sc *= 0.65
        if float(r["cvar_5pct_5d"]) < cfg["tail_cvar_limit"]:
            sc *= 0.50
        cands.append((r["ticker"], r["sector"], sc, sigma))

    if not cands:
        return {}

    cands.sort(key=lambda x: x[2], reverse=True)
    top_c = cands[:12]
    s_cap = float(cfg["max_single_weight"])
    sec_cap = float(cfg["max_sector_weight"])

    raw_map = {tk: sc for tk, _, sc, _ in top_c}
    sec_map = {tk: sec for tk, sec, _, _ in top_c}
    sig_map = {tk: sg for tk, _, _, sg in top_c}

    # 双约束投影归一化 (单票 <= 15%, 单行业 <= 30%)
    tot_sc = sum(raw_map.values())
    weights = {tk: raw_map[tk] / tot_sc for tk in raw_map}

    for _ in range(12):
        changed = False
        for tk in list(weights):
            if weights[tk] > s_cap:
                weights[tk] = s_cap
                changed = True
        sec_totals = {}
        for tk, w in weights.items():
            sec_totals[sec_map[tk]] = sec_totals.get(sec_map[tk], 0.0) + w
        for sec_name, stot in sec_totals.items():
            if stot > sec_cap + 1e-9:
                ratio = sec_cap / stot
                for tk in weights:
                    if sec_map[tk] == sec_name:
                        weights[tk] *= ratio
                changed = True
        cur_sum = sum(weights.values())
        if cur_sum < 0.999:
            free = [
                tk for tk in weights
                if weights[tk] < s_cap - 1e-6 and sum(weights[x] for x in weights if sec_map[x] == sec_map[tk]) < sec_cap - 1e-6
            ]
            if free:
                rem = 1.0 - cur_sum
                f_sc = sum(raw_map[tk] for tk in free)
                if f_sc > 0:
                    for tk in free:
                        add_w = rem * (raw_map[tk] / f_sc)
                        sec_room = max(0.0, sec_cap - sum(weights[x] for x in weights if sec_map[x] == sec_map[tk]))
                        weights[tk] = min(s_cap, weights[tk] + min(add_w, sec_room))
                    changed = True
        if not changed:
            break

    # 跨行业相关系数约 0.35 下的组合波动率目标控制
    var_diag = sum((weights[tk] * sig_map[tk]) ** 2 for tk in weights)
    sum_ws = sum(weights[tk] * sig_map[tk] for tk in weights)
    est_vol = math.sqrt(max(0.65 * var_diag + 0.35 * (sum_ws ** 2), 1e-10))
    exp_cap = min(1.0, cfg["target_weekly_vol"] / max(est_vol, 1e-6))
    csum = sum(weights.values())
    if csum > exp_cap and csum > 0:
        scale = exp_cap / csum
        weights = {tk: w * scale for tk, w in weights.items()}
    return {tk: w for tk, w in weights.items() if w > 1e-5}


def run_stage4b():
    import numpy as np
    import pandas as pd
    from pydantic import BaseModel, Field
    from google.genai import types

    configure_local_network()
    logger = setup_logger("Stage4B_MS50")
    update_state(
        stage_id="stage4b", stage_status="in_progress", stage_progress=2,
        stage_detail="初始化标普 10 大行业 50 股全市场数据集...",
        overall_status="running",
        current_banner="第 5 步：正在开展 10 大 GICS 一级行业 50 股全市场大规模扩展实验（4万根K线 + 行业分散风控）...",
    )

    anon_path = OUTPUT_DIR / "multisector50_anon_mapping.json"
    if anon_path.exists():
        anon_map = json.loads(anon_path.read_text(encoding="utf-8"))["ticker_to_anon"]
    else:
        rng = random.Random(2026050)
        shuf = list(MS50_TICKERS)
        rng.shuffle(shuf)
        anon_map = {tk: f"MS50_ASSET_{i+1:02d}" for i, tk in enumerate(shuf)}
        anon_path.write_text(json.dumps({"ticker_to_anon": anon_map}, indent=2), encoding="utf-8")

    cik_map = load_sec_master_cik_map(MS50_TICKERS, logger)
    df_raw = fetch_ms50_ohlcv(logger)
    df_ctx = build_ms50_sec_pit_context(df_raw, cik_map, anon_map, logger)
    df_sig = train_and_sample_ms50_kronos(df_raw, anon_map, logger)

    df_panel = pd.merge(
        df_sig,
        df_ctx.drop(columns=["anon_ticker"], errors="ignore"),
        on=["date", "ticker"],
        how="inner",
    ).sort_values(["date", "ticker"]).reset_index(drop=True)
    logger.info(f"全市场 50 股盲测调仓面板就绪: {df_panel['date'].nunique()} 个调仓周 x 50 股 = {len(df_panel):,} 个跨行业截面决策点")

    from google import genai
    api_key = load_local_api_key()
    if not api_key:
        raise RuntimeError("未读取到有效的 GEMINI_API_KEY")
    update_state("stage4b", "in_progress", 57, "正在连接 Gemini Flash-Lite / Flash 启动 10 大行业 50 股跨板块分级辩论...")
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=35000))
    flash_model, pro_model = resolve_gemini_models(client, logger)
    # 在 50 股全市场高并发评测中优先使用低延迟高吞吐的 gemini-3.5-flash 作为深度辩论模型，确保稳定高速完成
    try:
        r_probe = client.models.generate_content(model="gemini-3.5-flash", contents="Reply OK")
        if r_probe and r_probe.text:
            pro_model = "gemini-3.5-flash"
            logger.info(f"[50股全市场辩论加速] 轻量通道: {flash_model} | 深度三步辩论通道: {pro_model}")
    except Exception:
        pass

    db_path = OUTPUT_DIR / "multisector50_decisions_cache.sqlite"
    db_lock = threading.Lock()
    db_conn = sqlite3.connect(str(db_path), check_same_thread=False)
    db_conn.execute("""
    CREATE TABLE IF NOT EXISTS ms50_decisions (
        exp_mode TEXT NOT NULL,
        decision_date TEXT NOT NULL,
        asset_key TEXT NOT NULL,
        route_tier TEXT NOT NULL,
        model_used TEXT NOT NULL,
        stance TEXT NOT NULL,
        conviction REAL NOT NULL,
        expected_ret_5d REAL NOT NULL,
        risk_flag TEXT NOT NULL,
        bull_argument TEXT,
        bear_argument TEXT,
        judge_rationale TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (exp_mode, decision_date, asset_key)
    )
    """)
    db_conn.commit()

    class ResearcherSchema(BaseModel):
        thesis_headline: str = Field(description="1-sentence core argument citing concrete numbers in Simplified Chinese.")
        evidence_link: str = Field(description="How SEC financials and Kronos probability quantiles align or conflict in Simplified Chinese.")
        tail_risk_note: str = Field(description="Critique of downside VaR/CVaR or upside asymmetry in Simplified Chinese.")

    class JudgeSchema(BaseModel):
        stance: str = Field(description="Must be one of: BUY, HOLD, AVOID")
        conviction: float = Field(description="Signed conviction score between -1.0 and +1.0")
        expected_ret_5d_pct: float = Field(description="Expected 5-day return in percentage points, e.g. 1.25")
        risk_flag: str = Field(description="Must be one of: NORMAL, ELEVATED_VOL, TAIL_RISK_VETO")
        rationale: str = Field(description="2 concise sentences in Simplified Chinese explaining the decision.")

    def call_llm(model_id: str, sys_inst: str, prompt: str, schema_cls, temp: float = 0.15):
        last_err = None
        for att in range(MS50_CFG["max_retries"]):
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=sys_inst,
                        temperature=temp,
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                    ),
                )
                return json.loads(resp.text)
            except Exception as e:
                last_err = e
                time.sleep(min(20.0, (1.8 ** att) + 0.4 * (att + 1)))
        raise RuntimeError(f"Gemini API 调用失败 ({model_id}): {last_err}")

    def norm_j(raw: dict):
        st = str(raw.get("stance", "HOLD")).upper().strip()
        conv = float(np.clip(float(raw.get("conviction", 0.0)), -1.0, 1.0))
        if st not in ("BUY", "HOLD", "AVOID"):
            st = "BUY" if conv > 0.15 else ("AVOID" if conv < -0.15 else "HOLD")
        eret = float(np.clip(float(raw.get("expected_ret_5d_pct", 0.0)) / 100.0, -0.30, 0.30))
        rf = str(raw.get("risk_flag", "NORMAL")).upper().strip()
        if rf not in ("NORMAL", "ELEVATED_VOL", "TAIL_RISK_VETO"):
            rf = "NORMAL"
        return st, conv, eret, rf, str(raw.get("rationale", "")).strip()

    def eval_ms_row(r: dict, exp_mode: str) -> dict:
        dt_str = pd.Timestamp(r["date"]).strftime("%Y-%m-%d")
        akey = r["anon_ticker"]
        with db_lock:
            cur = db_conn.execute(
                "SELECT route_tier, model_used, stance, conviction, expected_ret_5d, risk_flag, "
                "bull_argument, bear_argument, judge_rationale FROM ms50_decisions "
                "WHERE exp_mode=? AND decision_date=? AND asset_key=?",
                (exp_mode, dt_str, akey),
            ).fetchone()
        if cur:
            return {
                "route_tier": cur[0], "model_used": cur[1], "stance": cur[2],
                "conviction": float(cur[3]), "expected_ret_5d": float(cur[4]), "risk_flag": cur[5],
                "bull_argument": cur[6] or "", "bear_argument": cur[7] or "", "judge_rationale": cur[8] or "",
                "date": r["date"], "ticker": r["ticker"], "sector": r["sector"], "anon_ticker": akey,
                "_cached": True,
            }

        brief = r["briefing_anonymized"]
        if exp_mode == "B3_TA_MS50":
            sys_i = "你是跨行业股票投研委员会（原版 TradingAgents），仅根据已披露财报、8-K 公告与传统技术指标给出未来 5 日交易判断，用简明中文填写理由。"
            j_raw = call_llm(flash_model, sys_i, f"{brief}\n\n请输出未来5日交易立场与置信度。", JudgeSchema)
            st, conv, eret, rf, rat = norm_j(j_raw)
            rec = {
                "route_tier": "SINGLE_TA", "model_used": flash_model,
                "stance": st, "conviction": conv, "expected_ret_5d": eret, "risk_flag": rf,
                "bull_argument": "", "bear_argument": "", "judge_rationale": rat,
            }
        else:
            k_blk = (
                f"[Multi-Sector Fine-Tuned Kronos 32-Path 5-Day Forecast]\n"
                f"- Mean Return: {r['mu_5d']*100:+.2f}% | Median: {r['median_5d']*100:+.2f}% | Win Rate P(ret>0): {r['p_win_5d']*100:.1f}%\n"
                f"- Dispersion sigma_5d: {r['sigma_5d']*100:.2f}% (Cross-Sector Z: {r['uncertainty_z']:+.2f})\n"
                f"- Tail Risk: 5% VaR = {r['var_5pct_5d']*100:+.2f}%, 5% CVaR = {r['cvar_5pct_5d']*100:+.2f}%, Upside Q95 = {r['upside_95pct_5d']*100:+.2f}%."
            )
            sign_clash = (float(r["fundamental_tech_score"]) * float(r["mu_5d"]) < -0.0005)
            need_debate = bool(int(r["high_uncertainty_flag"]) == 1 or sign_clash or int(r["in_earnings_window_10d"]) == 1)

            if not need_debate:
                sys_i = "你是跨行业量化与基本面评审组。当前该标的财报/技术面与 Kronos 32路径预测方向一致且分歧较低，请综合胜率与 CVaR 尾部风险给出简洁裁决。"
                j_raw = call_llm(flash_model, sys_i, f"{brief}\n\n{k_blk}\n\n请输出未来5日交易决策。", JudgeSchema)
                st, conv, eret, rf, rat = norm_j(j_raw)
                rec = {
                    "route_tier": "FAST_FLASH", "model_used": flash_model,
                    "stance": st, "conviction": conv, "expected_ret_5d": eret, "risk_flag": rf,
                    "bull_argument": "跨行业信号同向且低分歧，快速通道决策",
                    "bear_argument": "跨行业信号同向且低分歧，快速通道决策",
                    "judge_rationale": rat,
                }
            else:
                ev = f"{brief}\n\n{k_blk}"
                b_raw = call_llm(
                    pro_model,
                    "你是全行业多头研究员。请结合已披露财报盈利/负债质量与 Kronos 预测上行分位给出平实有力的看涨论据（简体中文，引用数字）。",
                    f"跨行业投研材料（信号冲突或高分歧）：\n{ev}\n\n请给出多头举证。", ResearcherSchema, temp=0.25,
                )
                b_txt = f"{b_raw.get('thesis_headline','')} {b_raw.get('evidence_link','')}"
                r_raw = call_llm(
                    pro_model,
                    "你是全行业空头与风控研究员。请针对多头论据直接反驳，指出基本面恶化/超买隐患及 5% CVaR 尾部下跌风险（简体中文，引用数字）。",
                    f"投研材料：\n{ev}\n\n【多头】：{b_txt}\n\n请给出空头反驳。", ResearcherSchema, temp=0.25,
                )
                r_txt = f"{r_raw.get('thesis_headline','')} {r_raw.get('tail_risk_note','')}"
                j_raw = call_llm(
                    pro_model,
                    "你是全行业投资组合风控裁判。对比多空论据与 5% CVaR 尾部风险做出最终裁决，下行尾部风险过高时标记 TAIL_RISK_VETO 或 AVOID。",
                    f"投研材料：\n{ev}\n\n【多头】：{b_txt}\n\n【空头】：{r_txt}\n\n请做出最终裁决。", JudgeSchema, temp=0.10,
                )
                st, conv, eret, rf, rat = norm_j(j_raw)
                rec = {
                    "route_tier": "DEEP_DEBATE_PRO", "model_used": pro_model,
                    "stance": st, "conviction": conv, "expected_ret_5d": eret, "risk_flag": rf,
                    "bull_argument": b_txt.strip(), "bear_argument": r_txt.strip(), "judge_rationale": rat,
                }

        with db_lock:
            db_conn.execute(
                """INSERT OR REPLACE INTO ms50_decisions
                (exp_mode, decision_date, asset_key, route_tier, model_used, stance, conviction,
                 expected_ret_5d, risk_flag, bull_argument, bear_argument, judge_rationale, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    exp_mode, dt_str, akey, rec["route_tier"], rec["model_used"], rec["stance"],
                    float(rec["conviction"]), float(rec["expected_ret_5d"]), rec["risk_flag"],
                    rec["bull_argument"], rec["bear_argument"], rec["judge_rationale"],
                    datetime.utcnow().isoformat() + "Z",
                ),
            )
            db_conn.commit()
        return {**rec, "date": r["date"], "ticker": r["ticker"], "sector": r["sector"], "anon_ticker": akey, "_cached": False}

    def run_ms_panel(exp_mode: str, label: str, p_start: int, p_end: int):
        recs = df_panel.to_dict(orient="records")
        out = []
        ntot = len(recs)
        done = 0
        with ThreadPoolExecutor(max_workers=MS50_CFG["max_workers"]) as pool:
            futs = {pool.submit(eval_ms_row, r, exp_mode): r for r in recs}
            for fut in as_completed(futs):
                res = fut.result()
                out.append(res)
                done += 1
                if done % 25 == 0 or done == ntot:
                    pct = p_start + int((done / max(ntot, 1)) * (p_end - p_start))
                    sample = None
                    if res.get("route_tier") == "DEEP_DEBATE_PRO" and not res.get("_cached"):
                        sample = {
                            "asset": f"{res['anon_ticker']} (10行业池)",
                            "date": pd.Timestamp(res["date"]).strftime("%Y-%m-%d"),
                            "tier": "全市场三步多空辩论",
                            "stance": res["stance"],
                            "conviction": f"{res['conviction']:+.2f}",
                            "bull": res["bull_argument"][:95],
                            "bear": res["bear_argument"][:95],
                            "judge": res["judge_rationale"][:110],
                        }
                    update_state("stage4b", "in_progress", pct, f"{label}: 已完成 {done}/{ntot} 个跨行业决策", debate_sample=sample)
        return pd.DataFrame(out).sort_values(["date", "ticker"]).reset_index(drop=True)

    logger.info("运行 10 大行业 50 股完整融合系统 (M2_Ours_MS50)...")
    df_m2_50 = run_ms_panel("M2_Ours_MS50", "50股全市场融合系统(M2)", 58, 82)

    logger.info("运行 10 大行业 50 股原版 TradingAgents 基线 (B3_TA_MS50)...")
    df_b3_50 = run_ms_panel("B3_TA_MS50", "50股原版TradingAgents(B3)", 82, 95)

    update_state("stage4b", "in_progress", 96, "正在计算 50 股全行业回测净值、行业归因与统计显著性检验...")
    p_b3 = pd.merge(df_panel, df_b3_50[["date", "ticker", "stance", "conviction", "expected_ret_5d", "risk_flag"]], on=["date", "ticker"])
    p_m2 = pd.merge(df_panel, df_m2_50[["date", "ticker", "route_tier", "stance", "conviction", "expected_ret_5d", "risk_flag"]], on=["date", "ticker"])

    def w_eq50(sub):
        n = len(sub)
        return {tk: 1.0 / n for tk in sub["ticker"]}

    def w_mom50(sub):
        s = sub.copy()
        s["sc"] = s["ret_20d_past"] * 100.0 + 0.5 * s["macd_hist_pct"] - 0.03 * (s["rsi_14"] - 50.0).abs()
        top10 = s.sort_values("sc", ascending=False).head(10)
        return {tk: 0.10 for tk in top10["ticker"]}

    def w_kronos50(sub):
        s = sub.copy()
        s["sc"] = s["mu_5d"] / (s["sigma_5d"] + 0.01) + 0.25 * s["cvar_5pct_5d"]
        top10 = s.sort_values("sc", ascending=False).head(10)
        return {tk: 0.10 for tk in top10["ticker"]}

    def w_ta50(sub):
        buys = sub[sub["conviction"] > 0.0].sort_values("conviction", ascending=False).head(10)
        if buys.empty:
            buys = sub.sort_values("conviction", ascending=False).head(5)
        k = len(buys)
        return {tk: 1.0 / k for tk in buys["ticker"]} if k > 0 else {}

    cbps = MS50_CFG["cost_bps"]
    ms_metrics, ms_navs = {}, {}
    ms_metrics["S&P十行业50股等权持有"], ms_navs["S&P十行业50股等权持有"] = run_unified_backtest(df_panel, w_eq50, cost_bps=cbps, buy_and_hold=True)
    ms_metrics["全行业传统量价动量(Top10)"], ms_navs["全行业传统量价动量(Top10)"] = run_unified_backtest(df_panel, w_mom50, cost_bps=cbps)
    ms_metrics["全行业微调Kronos选股(Top10)"], ms_navs["全行业微调Kronos选股(Top10)"] = run_unified_backtest(df_panel, w_kronos50, cost_bps=cbps)
    ms_metrics["全行业原版TradingAgents"], ms_navs["全行业原版TradingAgents"] = run_unified_backtest(p_b3, w_ta50, cost_bps=cbps)
    ms_metrics["全行业融合系统(Ours+行业限仓)"], ms_navs["全行业融合系统(Ours+行业限仓)"] = run_unified_backtest(
        p_m2, lambda sub: compute_sector_capped_weights(sub, MS50_CFG), cost_bps=cbps
    )

    df_ms_ab = pd.DataFrame(ms_metrics).T.reset_index().rename(columns={"index": "全市场策略组别"})
    df_ms_ab.to_csv(OUTPUT_DIR / "multisector50_ablation_metrics.csv", index=False, encoding="utf-8-sig")

    nav50_df = pd.DataFrame({"date": ms_navs["全行业融合系统(Ours+行业限仓)"]["date"]})
    for k, v in ms_navs.items():
        nav50_df[f"nav_{k}"] = v["nav"].values
        nav50_df[f"dd_{k}"] = v["drawdown"].values
        nav50_df[f"ret_{k}"] = v["net_ret"].values
    nav50_df.to_parquet(OUTPUT_DIR / "multisector50_nav_curves.parquet", index=False)

    # 计算 10 大 GICS 一级行业的实际持仓收益贡献与基准对比归因
    sec_contrib = {sec: 0.0 for sec in GICS_10_SECTORS}
    sec_bench = {sec: [] for sec in GICS_10_SECTORS}
    sec_alloc_weeks = {sec: 0.0 for sec in GICS_10_SECTORS}

    for d in sorted(p_m2["date"].unique()):
        sub = p_m2[p_m2["date"] == d]
        w_d = compute_sector_capped_weights(sub, MS50_CFG)
        rmap = dict(zip(sub["ticker"], sub["exec_open_ret_5d"]))
        for sec, tks in GICS_10_SECTORS.items():
            sec_r = float(np.mean([rmap.get(tk, 0.0) for tk in tks]))
            sec_bench[sec].append(sec_r)
        for tk, w in w_d.items():
            sec = TICKER_TO_SECTOR[tk]
            sec_contrib[sec] += w * float(rmap.get(tk, 0.0))
            sec_alloc_weeks[sec] += w

    n_wks = max(p_m2["date"].nunique(), 1)
    sec_rows = []
    for sec in GICS_10_SECTORS:
        b_cum = float(np.prod([1.0 + x for x in sec_bench[sec]]) - 1.0)
        sec_rows.append({
            "GICS一级行业": sec,
            "sector_en": SECTOR_EN_MAP.get(sec, sec),
            "板块等权累计涨跌": round(b_cum, 4),
            "系统平均配置权重": round(sec_alloc_weeks[sec] / n_wks, 4),
            "组合净收益贡献(pct)": round(sec_contrib[sec] * 100.0, 2),
        })
    df_sec_attr = pd.DataFrame(sec_rows).sort_values("组合净收益贡献(pct)", ascending=True)
    df_sec_attr.to_csv(OUTPUT_DIR / "multisector50_sector_attribution.csv", index=False, encoding="utf-8-sig")

    # 显著性检验与分级调用统计
    r_ours50 = ms_navs["全行业融合系统(Ours+行业限仓)"]["net_ret"].iloc[1:].values
    ms_sig_tests = {}
    for b_key in ["S&P十行业50股等权持有", "全行业微调Kronos选股(Top10)", "全行业原版TradingAgents"]:
        ms_sig_tests[f"Ours50_vs_{b_key}"] = significance_tests(r_ours50, ms_navs[b_key]["net_ret"].iloc[1:].values)

    tc50 = df_m2_50["route_tier"].value_counts().to_dict()
    n_flash50 = int(tc50.get("FAST_FLASH", 0))
    n_pro50 = int(tc50.get("DEEP_DEBATE_PRO", 0))
    calls_used50 = n_flash50 * 1 + n_pro50 * 3
    calls_full50 = len(df_m2_50) * 3
    save_pct50 = round((1.0 - calls_used50 / max(calls_full50, 1)) * 100.0, 2)

    # 绘制图 7（严格遵循 NeurIPS 英文顶会极简排版风格：无冗余文字、短图例、高对比配色+线型区分）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})
    styles50 = [
        ("全行业融合系统(Ours+行业限仓)", "Ours (Sector-Capped)", "#0072B2", "-", 2.5),
        ("全行业微调Kronos选股(Top10)", "Kronos-FT", "#009E73", "-.", 1.8),
        ("全行业原版TradingAgents", "TradingAgents", "#D55E00", "--", 1.8),
        ("全行业传统量价动量(Top10)", "Momentum", "#CC79A7", ":", 1.6),
        ("S&P十行业50股等权持有", "Equal-Weight (50)", "#6B7280", "--", 1.5),
    ]
    for k_cn, lbl_en, col, ls, lw in styles50:
        tr = ms_navs[k_cn]
        ax1.plot(tr["date"], tr["nav"], color=col, linestyle=ls, linewidth=lw, label=lbl_en)
    ax1.set_title("(a) S&P 10-Sector 50-Stock Wealth", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("Cumulative Wealth", fontsize=10)
    ax1.tick_params(axis="x", rotation=20, labelsize=8.5)
    ax1.tick_params(axis="y", labelsize=9)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

    sec_en_labels = [SECTOR_EN_MAP.get(s, s) for s in df_sec_attr["GICS一级行业"]]
    cols_bar = ["#D55E00" if v < 0 else "#0072B2" for v in df_sec_attr["组合净收益贡献(pct)"]]
    bars2 = ax2.barh(sec_en_labels, df_sec_attr["组合净收益贡献(pct)"], color=cols_bar, alpha=0.88, height=0.66)
    ax2.axvline(0.0, color="#14242B", linewidth=0.9)
    ax2.margins(x=0.22)
    for b, val in zip(bars2, df_sec_attr["组合净收益贡献(pct)"]):
        offset = 0.08 if val >= 0 else -0.08
        ha_align = "left" if val >= 0 else "right"
        ax2.text(val + offset, b.get_y() + b.get_height() / 2.0, f"{val:+.1f}%", va="center", ha=ha_align, fontsize=8.0, color="#14242B")
    ax2.set_title("(b) Return Contribution by GICS Sector", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Net Contribution (%)", fontsize=10)
    ax2.tick_params(labelsize=8.8)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig07_multisector50_expansion.png", dpi=300)
    fig.savefig(FIG_DIR / "fig07_multisector50_expansion.pdf")
    plt.close(fig)

    m_win = ms_metrics["全行业融合系统(Ours+行业限仓)"]
    ms_summary = {
        "n_stocks": len(MS50_TICKERS),
        "n_sectors": len(GICS_10_SECTORS),
        "total_daily_klines": int(len(df_raw)),
        "total_rebal_decisions": int(len(df_panel)),
        "api_call_reduction_pct": save_pct50,
        "deep_debate_trigger_pct": round(100.0 * n_pro50 / max(len(df_m2_50), 1), 2),
        "ablation_metrics": df_ms_ab.to_dict(orient="records"),
        "sector_attribution": df_sec_attr.sort_values("组合净收益贡献(pct)", ascending=False).to_dict(orient="records"),
        "significance_tests": ms_sig_tests,
    }
    (OUTPUT_DIR / "stage4b_multisector_summary.json").write_text(json.dumps(ms_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        f"阶段 4B 全市场 50 股扩展实验完成！融合系统累计收益={m_win['累计收益率']*100:+.2f}%, "
        f"Sharpe={m_win['夏普比率']:.2f}, 最大回撤={m_win['最大回撤']*100:.2f}%, API 节省={save_pct50:.1f}%"
    )
    update_state(
        stage_id="stage4b", stage_status="done", stage_progress=100,
        stage_detail=f"10大行业50股全市场验证完成 | Sharpe={m_win['夏普比率']:.2f}, 回撤={m_win['最大回撤']*100:.1f}%",
        metrics_patch={
            "50股全市场融合夏普率": f"{m_win['夏普比率']:.2f} (收益 {m_win['累计收益率']*100:+.1f}%)",
            "50股全市场最大回撤": f"{m_win['最大回撤']*100:.2f}%",
        },
        deliverable="multisector50_ablation_metrics.csv",
    )


if __name__ == "__main__":
    run_stage4b()
