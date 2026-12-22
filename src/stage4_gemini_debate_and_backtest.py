# -*- coding: utf-8 -*-
"""
阶段 4（成员 4 与成员 5 回测模块）：
1. 按信号分歧程度分级调用 Gemini Flash / Pro 执行多角色多空辩论（多头研究员 -> 空头研究员 -> 风控裁判），全程 SQLite 断点续跑。
2. 统一按 T+1 开盘价成交、单边换手计收双边 15 bps 成本，完成 6 组完整消融策略回测。
3. 开展实名 vs. 匿名大模型品牌记忆偏见对照实验，并执行 Newey-West HAC t 检验与分块 Bootstrap 夏普率显著性检验。
"""
import os
import sys
import json
import time
import math
import sqlite3
import threading
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import (
    OUTPUT_DIR, FIG_DIR,
    configure_local_network, load_local_api_key, setup_logger, update_state, configure_chinese_matplotlib,
)

BACKTEST_CFG = {
    "max_workers": 8,
    "max_retries": 6,
    "cost_bps": 15.0,
    "max_single_weight": 0.25,
    "tail_cvar_limit": -0.075,
    "target_weekly_vol": 0.048,
    "leakage_audit_weeks": 10,
}


def wait_for_validated_gemini_client(logger, wait_forever: bool = True):
    from google import genai
    from src.common import ENV_LOCAL_FILE

    last_bad_key = None
    while True:
        key = load_local_api_key()
        if key and key != last_bad_key:
            if key.startswith("gen-lang-client") or len(key) < 30:
                logger.warning("检测到填入的是 Google Cloud 项目 ID (gen-lang-client-...) 而非 AIzaSy 开头的 API Key，继续等待正确密钥...")
                last_bad_key = key
                os.environ.pop("GEMINI_API_KEY", None)
                os.environ.pop("GOOGLE_API_KEY", None)
                update_state(
                    stage_id="stage4", stage_status="waiting", stage_progress=0,
                    stage_detail="⚠️ 当前粘贴的是项目 ID (gen-lang-client-...)，请粘贴 AIzaSy 开头的 39 位 API Key",
                    overall_status="waiting_api_key",
                    current_banner="⚠️ 您刚才填入的是项目 ID (gen-lang-client-...)，请复制 AI Studio 中以 AIzaSy 开头的 39 位密钥重新保存！",
                )
            else:
                try:
                    update_state(
                        stage_id="stage4", stage_status="in_progress", stage_progress=2,
                        stage_detail="已读取密钥，正在验证 Gemini Flash / Pro 接口连通性...",
                        overall_status="running",
                        current_banner="阶段 4/5：正在验证 Gemini API 密钥并启动分级多角色多空辩论回测...",
                    )
                    from google.genai import types
                    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30000))
                    flash_m, pro_m = resolve_gemini_models(client, logger)
                    return client, flash_m, pro_m
                except Exception as e:
                    err_s = str(e)
                    if "API_KEY_INVALID" in err_s or "API key not valid" in err_s:
                        logger.warning(f"填入的 API Key 验证未通过 (API_KEY_INVALID)，等待重新输入有效密钥...")
                        last_bad_key = key
                        os.environ.pop("GEMINI_API_KEY", None)
                        os.environ.pop("GOOGLE_API_KEY", None)
                        update_state(
                            stage_id="stage4", stage_status="waiting", stage_progress=0,
                            stage_detail="⚠️ API Key 无效，请确认粘贴以 AIzaSy 开头的完整 Google AI Studio 密钥",
                            overall_status="waiting_api_key",
                            current_banner="⚠️ Gemini API Key 校验未通过，请在上方重新粘贴 AIzaSy 开头的有效密钥并点击保存！",
                        )
                    else:
                        raise

        if not wait_forever:
            raise RuntimeError("尚未配置有效的 GEMINI_API_KEY")

        if last_bad_key is None and not key:
            update_state(
                stage_id="stage4", stage_status="waiting", stage_progress=0,
                stage_detail="等待在看板顶部或对话中填入 AIzaSy 开头的 Gemini API Key...",
                overall_status="waiting_api_key",
                current_banner="前 3 阶段 GPU 微调与多规模对比已全部完成！请填入 AIzaSy 开头的 Gemini API Key，阶段 4 将在 2 秒内自动接续运行。",
            )
        time.sleep(2.0)


def resolve_gemini_models(client, logger) -> tuple[str, str]:
    available = []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            if name:
                available.append(name)
    except Exception as e:
        logger.warning(f"获取模型列表返回异常，将逐一探测候选模型: {e}")

    # 按 2026 年最新可用模型优先级依次实测连通性（自动跳过已下线的 404 旧型号）
    flash_candidates = [
        "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.6-flash"
    ]
    pro_candidates = [
        "gemini-3.5-flash", "gemini-4-carbon", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"
    ]

    def pick_working(cands: list[str], fallback_substr: str):
        ordered = [m for m in cands if (not available or m in available)]
        if available:
            for m in available:
                if fallback_substr in m and m not in ordered and all(x not in m for x in ("image", "tts", "audio", "embedding", "nano")):
                    ordered.append(m)
        last_err = None
        for m in ordered:
            try:
                r = client.models.generate_content(model=m, contents="Reply OK")
                logger.info(f"[模型实测连通] {m} -> {(r.text or '').strip()[:16]}")
                return m
            except Exception as e:
                last_err = e
                logger.warning(f"候选模型 {m} 暂不可用，自动尝试下一个: {str(e)[:110]}")
        raise RuntimeError(f"未找到可用 Gemini 模型: {last_err}")

    chosen_flash = pick_working(flash_candidates, "flash")
    try:
        chosen_pro = pick_working(pro_candidates, "flash")
    except Exception:
        chosen_pro = chosen_flash

    logger.info(f"最终选定分级模型 | 轻量快速通道: {chosen_flash} | 深度多空辩论通道: {chosen_pro}")
    return chosen_flash, chosen_pro


def compute_dynamic_risk_weights(sub_df, cfg: dict) -> dict[str, float]:
    """
    结合多空辩论置信度与 Kronos 32 路径波动率/CVaR 的动态仓位分配（单票上限 25%，组合波动率约束）。
    """
    candidates = []
    for _, r in sub_df.iterrows():
        if r["risk_flag"] == "TAIL_RISK_VETO" or r["stance"] == "AVOID" or float(r["conviction"]) <= 0.08:
            continue
        blended_ret = 0.60 * float(r["mu_5d"]) + 0.40 * float(r["expected_ret_5d"])
        signal = float(r["conviction"]) * max(0.0, blended_ret + 0.004 * (float(r["p_win_5d"]) - 0.5))
        if signal <= 0.0:
            continue

        sigma = max(float(r["sigma_5d"]), 0.008)
        cvar_excess = max(0.0, abs(min(0.0, float(r["cvar_5pct_5d"]))) - abs(cfg["tail_cvar_limit"]))
        risk_denom = (sigma ** 2) + 2.5 * (cvar_excess ** 2) + 1e-4
        score = signal / risk_denom
        if r["risk_flag"] == "ELEVATED_VOL":
            score *= 0.65
        if float(r["cvar_5pct_5d"]) < cfg["tail_cvar_limit"]:
            score *= 0.50
        candidates.append((r["ticker"], score, sigma))

    if not candidates:
        return {}

    candidates.sort(key=lambda x: x[1], reverse=True)
    top_c = candidates[:8]
    cap = float(cfg["max_single_weight"])
    raw_map = {tk: sc for tk, sc, _ in top_c}
    sig_map = {tk: sg for tk, _, sg in top_c}

    # 单票上限 25% 约束下的迭代比例重分配
    weights = {tk: 0.0 for tk in raw_map}
    rem = 1.0
    free = list(raw_map.keys())
    for _ in range(len(top_c)):
        if rem <= 1e-8 or not free:
            break
        tot = sum(raw_map[tk] for tk in free)
        if tot <= 0:
            break
        hit_cap = False
        for tk in list(free):
            w = rem * (raw_map[tk] / tot)
            if w >= cap - 1e-9:
                weights[tk] = cap
                rem -= cap
                free.remove(tk)
                hit_cap = True
                break
        if not hit_cap:
            for tk in free:
                weights[tk] = rem * (raw_map[tk] / tot)
            break

    # 组合周波动率过高时按比例收缩总仓位、留存部分现金避险
    var_diag = sum((weights[tk] * sig_map[tk]) ** 2 for tk in weights)
    sum_ws = sum(weights[tk] * sig_map[tk] for tk in weights)
    est_port_vol = math.sqrt(max(0.50 * var_diag + 0.50 * (sum_ws ** 2), 1e-10))
    exposure_cap = min(1.0, cfg["target_weekly_vol"] / max(est_port_vol, 1e-6))
    cur_sum = sum(weights.values())
    if cur_sum > exposure_cap and cur_sum > 0:
        scale = exposure_cap / cur_sum
        weights = {tk: w * scale for tk, w in weights.items()}
    return {tk: w for tk, w in weights.items() if w > 1e-5}


def run_unified_backtest(panel_df, weight_fn, cost_bps: float = 15.0, buy_and_hold: bool = False):
    """
    统一按 T+1 日开盘价成交 (exec_open_ret_5d)，单边换手率 TO = 0.5 * sum(|w_new - w_old|)，
    每次调仓费用 = TO * cost_bps / 10000。
    """
    import numpy as np
    import pandas as pd

    dates_sorted = sorted(panel_df["date"].unique())
    prev_w = {}
    nav = 1.0
    traj = [{"date": dates_sorted[0], "nav": 1.0, "net_ret": 0.0, "turnover": 0.0, "gross_exposure": 0.0}]

    for idx, d in enumerate(dates_sorted):
        sub = panel_df[panel_df["date"] == d].copy()
        ret_map = dict(zip(sub["ticker"], sub["exec_open_ret_5d"]))

        if buy_and_hold and idx > 0:
            new_w = dict(prev_w)
            turnover = 0.0
        else:
            new_w = weight_fn(sub)
            all_tks = set(prev_w.keys()) | set(new_w.keys())
            turnover = 0.5 * sum(abs(new_w.get(tk, 0.0) - prev_w.get(tk, 0.0)) for tk in all_tks)

        gross_ret = sum(w * float(ret_map.get(tk, 0.0)) for tk, w in new_w.items())
        fee = turnover * (cost_bps / 10000.0)
        net_ret = gross_ret - fee
        nav *= (1.0 + net_ret)
        end_dt = pd.Timestamp(sub["exec_exit_date"].iloc[0])

        traj.append({
            "date": end_dt,
            "nav": nav,
            "net_ret": net_ret,
            "turnover": turnover,
            "gross_exposure": float(sum(new_w.values())),
        })

        # 期末持仓权重随各标的实际涨跌自然漂移，确保下一期换手率计算精确反映真实调仓额
        end_vals = {tk: w * (1.0 + float(ret_map.get(tk, 0.0))) for tk, w in new_w.items()}
        cash_val = max(0.0, 1.0 - sum(new_w.values()))
        denom = sum(end_vals.values()) + cash_val
        prev_w = {tk: v / denom for tk, v in end_vals.items()} if denom > 0 else {}

    df_traj = pd.DataFrame(traj)
    rets = df_traj["net_ret"].iloc[1:].values.astype(np.float64)
    ann_fac = 252.0 / 5.0
    cum_ret = float(nav - 1.0)
    ann_ret = float((nav ** (ann_fac / max(len(rets), 1))) - 1.0)
    ann_vol = float(np.std(rets, ddof=1) * math.sqrt(ann_fac)) if len(rets) > 1 else 0.0
    down = rets[rets < 0.0]
    down_vol = float(np.std(down, ddof=1) * math.sqrt(ann_fac)) if len(down) > 1 else max(ann_vol, 1e-8)

    sharpe = float(ann_ret / max(ann_vol, 1e-8))
    sortino = float(ann_ret / max(down_vol, 1e-8))
    nav_arr = df_traj["nav"].values
    peaks = np.maximum.accumulate(nav_arr)
    dd_arr = (nav_arr - peaks) / peaks
    mdd = float(np.min(dd_arr))
    calmar = float(ann_ret / max(abs(mdd), 0.005))

    summary = {
        "累计收益率": round(cum_ret, 4),
        "年化收益率": round(ann_ret, 4),
        "年化波动率": round(ann_vol, 4),
        "夏普比率": round(sharpe, 4),
        "索提诺比率": round(sortino, 4),
        "卡玛比率": round(calmar, 4),
        "最大回撤": round(mdd, 4),
        "周胜率": round(float(np.mean(rets > 0.0)), 4),
        "周均单边换手": round(float(df_traj["turnover"].iloc[1:].mean()), 4),
        "平均总仓位": round(float(df_traj["gross_exposure"].iloc[1:].mean()), 4),
    }
    df_traj["drawdown"] = dd_arr
    return summary, df_traj


def significance_tests(ret_ours, ret_base, n_boot: int = 2000, seed: int = 42) -> dict:
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(seed)
    diff = ret_ours - ret_base
    n = len(diff)
    ann_fac = math.sqrt(252.0 / 5.0)

    mean_d = float(np.mean(diff))
    centered = diff - mean_d
    gamma0 = float(np.sum(centered ** 2)) / max(n, 1)
    gamma1 = float(np.sum(centered[1:] * centered[:-1])) / max(n, 1) if n > 1 else 0.0
    nw_var = max((gamma0 + gamma1) / max(n, 1), 1e-12)
    nw_t = mean_d / math.sqrt(nw_var)
    p_nw = float(1.0 - stats.t.cdf(nw_t, df=max(n - 1, 1)))

    sr_diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - 1), size=max(1, (n + 1) // 2))
        idx = np.concatenate([[s, min(s + 1, n - 1)] for s in starts])[:n]
        ra, rb = ret_ours[idx], ret_base[idx]
        sra = (np.mean(ra) / (np.std(ra, ddof=1) + 1e-8)) * ann_fac
        srb = (np.mean(rb) / (np.std(rb, ddof=1) + 1e-8)) * ann_fac
        sr_diffs.append(float(sra - srb))

    ci_lo, ci_hi = np.percentile(sr_diffs, [2.5, 97.5])
    boot_p = float(np.mean(np.array(sr_diffs) <= 0.0))
    return {
        "周均超额收益(bps)": round(mean_d * 10000.0, 2),
        "Newey_West_t统计量": round(nw_t, 3),
        "单侧p值(NW)": round(p_nw, 4),
        "夏普提升95%置信区间": f"[{ci_lo:+.2f}, {ci_hi:+.2f}]",
        "Bootstrap_p值": round(boot_p, 4),
    }


def run_stage4(wait_for_key: bool = True):
    import numpy as np
    import pandas as pd
    from pydantic import BaseModel, Field
    from google import genai
    from google.genai import types

    configure_local_network()
    logger = setup_logger("Stage4")
    client, flash_model, pro_model = wait_for_validated_gemini_client(logger, wait_forever=wait_for_key)

    df_kronos = pd.read_parquet(OUTPUT_DIR / "kronos_mc32_signals_full.parquet")
    df_kronos["date"] = pd.to_datetime(df_kronos["date"]).dt.tz_localize(None)
    df_ctx = pd.read_parquet(OUTPUT_DIR / "pit_multimodal_context.parquet")
    df_ctx["date"] = pd.to_datetime(df_ctx["date"]).dt.tz_localize(None)

    df_test = pd.merge(
        df_kronos[df_kronos["split"] == "test"],
        df_ctx.drop(columns=["anon_ticker", "exec_open_ret_5d", "exec_exit_date"], errors="ignore"),
        on=["date", "ticker"],
        how="inner",
    ).sort_values(["date", "ticker"]).reset_index(drop=True)

    all_dates = sorted(df_test["date"].unique())
    rebal_dates = all_dates[::5]
    df_rebal = df_test[df_test["date"].isin(rebal_dates)].copy().reset_index(drop=True)
    logger.info(f"样本外盲测周频调仓面板: {len(rebal_dates)} 个调仓周 x 20 只标的 = {len(df_rebal)} 个决策点")

    db_path = OUTPUT_DIR / "agent_decisions_cache.sqlite"
    db_lock = threading.Lock()
    db_conn = sqlite3.connect(str(db_path), check_same_thread=False)
    db_conn.execute("""
    CREATE TABLE IF NOT EXISTS agent_decisions (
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
        prompt_tokens INTEGER DEFAULT 0,
        completion_tokens INTEGER DEFAULT 0,
        created_at TEXT NOT NULL,
        PRIMARY KEY (exp_mode, decision_date, asset_key)
    )
    """)
    db_conn.commit()

    class ResearcherSchema(BaseModel):
        thesis_headline: str = Field(description="1-sentence core argument citing concrete numbers in Simplified Chinese.")
        evidence_link: str = Field(description="How SEC financials and Kronos probability quantiles support or conflict in Simplified Chinese.")
        tail_risk_note: str = Field(description="Assessment of downside VaR/CVaR or upside asymmetry in Simplified Chinese.")

    class JudgeSchema(BaseModel):
        stance: str = Field(description="Must be one of: BUY, HOLD, AVOID")
        conviction: float = Field(description="Signed conviction score between -1.0 and +1.0")
        expected_ret_5d_pct: float = Field(description="Expected 5-day return in percentage points, e.g. 1.35 for +1.35%")
        risk_flag: str = Field(description="Must be one of: NORMAL, ELEVATED_VOL, TAIL_RISK_VETO")
        rationale: str = Field(description="2 concise sentences in Simplified Chinese explaining the decision without jargon.")

    def call_llm(model_id: str, sys_inst: str, prompt: str, schema_cls, temp: float = 0.15):
        last_err = None
        for att in range(BACKTEST_CFG["max_retries"]):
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
                usage = getattr(resp, "usage_metadata", None)
                pt = int(getattr(usage, "prompt_token_count", 0) or 0)
                ct = int(getattr(usage, "candidates_token_count", 0) or 0)
                return json.loads(resp.text), pt, ct
            except Exception as e:
                last_err = e
                time.sleep((2.0 ** att) + 0.3 * (att + 1))
        raise RuntimeError(f"Gemini API 重试失败 ({model_id}): {last_err}")

    def fmt_kronos_block(r: dict, full_dist: bool) -> str:
        if not full_dist:
            return f"[Kronos K-Line Point Forecast] Predicted 5-Day Mean Return: {r['mu_5d']*100:+.2f}%."
        return (
            f"[Fine-Tuned Kronos 32-Path Monte Carlo 5-Day Forecast]\n"
            f"- Expected Mean Return: {r['mu_5d']*100:+.2f}% | Median Return: {r['median_5d']*100:+.2f}%\n"
            f"- Positive Return Win Rate P(ret > 0): {r['p_win_5d']*100:.1f}%\n"
            f"- Path Std Dev (sigma_5d): {r['sigma_5d']*100:.2f}% | IQR (Q75-Q25): {r['iqr_5d']*100:.2f}% "
            f"(Cross-Sectional Uncertainty Z: {r['uncertainty_z']:+.2f})\n"
            f"- Downside Tail Risk: 5% VaR = {r['var_5pct_5d']*100:+.2f}%, 5% CVaR = {r['cvar_5pct_5d']*100:+.2f}%, "
            f"Mean Intra-Week Max Drawdown = {r['max_intrawindow_dd_mean']*100:+.2f}%\n"
            f"- Upside 95th Percentile (Q95): {r['upside_95pct_5d']*100:+.2f}% | Predicted Volume Ratio: {r['vol_surge_ratio']:.2f}x."
        )

    def norm_judge(raw: dict):
        st = str(raw.get("stance", "HOLD")).upper().strip()
        conv = float(np.clip(float(raw.get("conviction", 0.0)), -1.0, 1.0))
        if st not in ("BUY", "HOLD", "AVOID"):
            st = "BUY" if conv > 0.15 else ("AVOID" if conv < -0.15 else "HOLD")
        eret = float(np.clip(float(raw.get("expected_ret_5d_pct", 0.0)) / 100.0, -0.30, 0.30))
        rf = str(raw.get("risk_flag", "NORMAL")).upper().strip()
        if rf not in ("NORMAL", "ELEVATED_VOL", "TAIL_RISK_VETO"):
            rf = "NORMAL"
        return st, conv, eret, rf, str(raw.get("rationale", "")).strip()

    def eval_one(row_dict: dict, exp_mode: str) -> dict:
        dt_str = pd.Timestamp(row_dict["date"]).strftime("%Y-%m-%d")
        use_real = (exp_mode == "AUDIT_RealName")
        asset_key = row_dict["ticker"] if use_real else row_dict["anon_ticker"]

        with db_lock:
            cur = db_conn.execute(
                "SELECT route_tier, model_used, stance, conviction, expected_ret_5d, risk_flag, "
                "bull_argument, bear_argument, judge_rationale, prompt_tokens, completion_tokens "
                "FROM agent_decisions WHERE exp_mode=? AND decision_date=? AND asset_key=?",
                (exp_mode, dt_str, asset_key),
            )
            cached = cur.fetchone()
        if cached:
            return {
                "route_tier": cached[0], "model_used": cached[1], "stance": cached[2],
                "conviction": float(cached[3]), "expected_ret_5d": float(cached[4]), "risk_flag": cached[5],
                "bull_argument": cached[6] or "", "bear_argument": cached[7] or "", "judge_rationale": cached[8] or "",
                "prompt_tokens": int(cached[9] or 0), "completion_tokens": int(cached[10] or 0),
                "date": row_dict["date"], "ticker": row_dict["ticker"], "anon_ticker": row_dict["anon_ticker"],
                "_from_cache": True,
            }

        brief = row_dict["briefing_realname"] if use_real else row_dict["briefing_anonymized"]

        if exp_mode == "B3_Vanilla_TA":
            sys_i = (
                "你是机构股票投研委员会（对应原版 TradingAgents 流程），综合财报基本面、8-K 公告与传统技术指标（RSI/MACD/动量）"
                "给出未来 5 个交易日的选股与风控判断。严禁引入外部知识，用简明中文填写理由。"
            )
            j_raw, pt, ct = call_llm(flash_model, sys_i, f"{brief}\n\n请输出未来5个交易日交易立场与置信度。", JudgeSchema)
            st, conv, eret, rf, rat = norm_judge(j_raw)
            rec = {
                "route_tier": "SINGLE_TA", "model_used": flash_model,
                "stance": st, "conviction": conv, "expected_ret_5d": eret, "risk_flag": rf,
                "bull_argument": "", "bear_argument": "", "judge_rationale": rat,
                "prompt_tokens": pt, "completion_tokens": ct,
            }
        elif exp_mode == "M1_Naive_Point":
            k_pt = fmt_kronos_block(row_dict, full_dist=False)
            sys_i = "你是量化股票分析师，结合当前已披露财报指标与时序模型给出的 5 日均值点预测做出交易决策，用简明中文填写理由。"
            j_raw, pt, ct = call_llm(flash_model, sys_i, f"{brief}\n\n{k_pt}\n\n请输出未来5个交易日交易立场与置信度。", JudgeSchema)
            st, conv, eret, rf, rat = norm_judge(j_raw)
            rec = {
                "route_tier": "NAIVE_POINT", "model_used": flash_model,
                "stance": st, "conviction": conv, "expected_ret_5d": eret, "risk_flag": rf,
                "bull_argument": "", "bear_argument": "", "judge_rationale": rat,
                "prompt_tokens": pt, "completion_tokens": ct,
            }
        else:
            k_full = fmt_kronos_block(row_dict, full_dist=True)
            f_sc = float(row_dict["fundamental_tech_score"])
            m_5d = float(row_dict["mu_5d"])
            sign_conflict = (abs(f_sc) > 0.12 and abs(m_5d) > 0.005 and (f_sc * m_5d < 0.0))
            need_debate = bool(
                int(row_dict["high_uncertainty_flag"]) == 1
                or sign_conflict
                or int(row_dict["in_earnings_window_10d"]) == 1
            )
            if not need_debate:
                sys_i = (
                    "你是量化与基本面联合评审组。当前该标的财报/技术面方向与 Kronos 32路径预测一致且路径波动较低，"
                    "请综合预期收益、胜率与 CVaR 尾部风险给出简洁裁决（理由用简明平实的中文，不要用晦涩套话）。"
                )
                j_raw, pt, ct = call_llm(flash_model, sys_i, f"{brief}\n\n{k_full}\n\n请汇总输出未来5日交易决策。", JudgeSchema)
                st, conv, eret, rf, rat = norm_judge(j_raw)
                rec = {
                    "route_tier": "FAST_FLASH", "model_used": flash_model,
                    "stance": st, "conviction": conv, "expected_ret_5d": eret, "risk_flag": rf,
                    "bull_argument": "信号一致且分歧较低，走轻量快速决策通道",
                    "bear_argument": "信号一致且分歧较低，走轻量快速决策通道",
                    "judge_rationale": rat,
                    "prompt_tokens": pt, "completion_tokens": ct,
                }
            else:
                ev = f"{brief}\n\n{k_full}"
                bull_sys = "你是买方多头研究员。请基于已披露财报与 Kronos 32路径预测中的上行分位/胜率数据，给出清晰平实的多头看涨论据（简体中文，引用具体数字，忌空话）。"
                b_raw, pt1, ct1 = call_llm(pro_model, bull_sys, f"投研材料（出现信号分歧）：\n{ev}\n\n请给出多头举证。", ResearcherSchema, temp=0.25)
                bull_txt = f"{b_raw.get('thesis_headline','')} {b_raw.get('evidence_link','')}"

                bear_sys = "你是买方空头与风控研究员。请针对多头观点直接反驳，重点指出估值/技术超买隐患、路径标准差以及 5% CVaR 尾部下跌风险（简体中文，引用具体数字，忌空话）。"
                r_raw, pt2, ct2 = call_llm(pro_model, bear_sys, f"投研材料：\n{ev}\n\n【多头观点】：{bull_txt}\n\n请给出空头反驳。", ResearcherSchema, temp=0.25)
                bear_txt = f"{r_raw.get('thesis_headline','')} {r_raw.get('tail_risk_note','')}"

                judge_sys = (
                    "你是投资组合风控裁判。请对比多空双方论据做出最终裁决：若 5% CVaR 下跌尾部风险过大且基本面不足以支撑，"
                    "应标记 TAIL_RISK_VETO 或 AVOID；只有风险收益比清晰占优时才给 BUY。理由用两句直白中文写清楚谁更有说服力。"
                )
                j_raw, pt3, ct3 = call_llm(
                    pro_model, judge_sys,
                    f"投研材料：\n{ev}\n\n【多头】：{bull_txt}\n\n【空头】：{bear_txt}\n\n请做出最终裁决。",
                    JudgeSchema, temp=0.10,
                )
                st, conv, eret, rf, rat = norm_judge(j_raw)
                rec = {
                    "route_tier": "DEEP_DEBATE_PRO", "model_used": pro_model,
                    "stance": st, "conviction": conv, "expected_ret_5d": eret, "risk_flag": rf,
                    "bull_argument": bull_txt.strip(), "bear_argument": bear_txt.strip(), "judge_rationale": rat,
                    "prompt_tokens": pt1 + pt2 + pt3, "completion_tokens": ct1 + ct2 + ct3,
                }

        with db_lock:
            db_conn.execute(
                """INSERT OR REPLACE INTO agent_decisions
                (exp_mode, decision_date, asset_key, route_tier, model_used, stance, conviction,
                 expected_ret_5d, risk_flag, bull_argument, bear_argument, judge_rationale,
                 prompt_tokens, completion_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    exp_mode, dt_str, asset_key,
                    rec["route_tier"], rec["model_used"], rec["stance"],
                    float(rec["conviction"]), float(rec["expected_ret_5d"]), rec["risk_flag"],
                    rec["bull_argument"], rec["bear_argument"], rec["judge_rationale"],
                    int(rec["prompt_tokens"]), int(rec["completion_tokens"]),
                    datetime.utcnow().isoformat() + "Z",
                ),
            )
            db_conn.commit()
        return {**rec, "date": row_dict["date"], "ticker": row_dict["ticker"], "anon_ticker": row_dict["anon_ticker"], "_from_cache": False}

    def run_panel(panel_df, exp_mode: str, label: str, prog_start: int, prog_end: int):
        recs = panel_df.to_dict(orient="records")
        out = []
        n_tot = len(recs)
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=BACKTEST_CFG["max_workers"]) as pool:
            futs = {pool.submit(eval_one, r, exp_mode): r for r in recs}
            for fut in as_completed(futs):
                res = fut.result()
                out.append(res)
                done_cnt += 1
                if done_cnt % 12 == 0 or done_cnt == n_tot:
                    pct = prog_start + int((done_cnt / max(n_tot, 1)) * (prog_end - prog_start))
                    sample_payload = None
                    if res.get("route_tier") == "DEEP_DEBATE_PRO" and not res.get("_from_cache"):
                        sample_payload = {
                            "asset": res["anon_ticker"] if exp_mode != "AUDIT_RealName" else res["ticker"],
                            "date": pd.Timestamp(res["date"]).strftime("%Y-%m-%d"),
                            "tier": "Pro 三步多空辩论",
                            "stance": res["stance"],
                            "conviction": f"{res['conviction']:+.2f}",
                            "bull": res["bull_argument"][:95],
                            "bear": res["bear_argument"][:95],
                            "judge": res["judge_rationale"][:110],
                        }
                    update_state(
                        "stage4", "in_progress", pct,
                        f"{label}: 已完成 {done_cnt}/{n_tot} 个截面决策",
                        debate_sample=sample_payload,
                    )
        return pd.DataFrame(out).sort_values(["date", "ticker"]).reset_index(drop=True)

    logger.info("1/4 运行融合策略 M2 (匿名盲测 + 32路径概率分布 + 分歧触发多空辩论)...")
    df_m2 = run_panel(df_rebal, "M2_Ours_Anon", "融合策略多空辩论(M2)", 5, 48)

    logger.info("2/4 运行原版多智能体基线 B3 (无 Kronos 概率预测)...")
    df_b3 = run_panel(df_rebal, "B3_Vanilla_TA", "原版 TradingAgents 基线(B3)", 48, 68)

    logger.info("3/4 运行简单点预测拼接基线 M1 (仅拼接均值预测，无路径分布与多空辩论)...")
    df_m1 = run_panel(df_rebal, "M1_Naive_Point", "简单均值拼接基线(M1)", 68, 84)

    audit_tickers = ["NVDA", "AAPL", "MSFT", "TSLA", "META", "AMD", "AVGO", "INTC"]
    audit_dates = rebal_dates[: min(len(rebal_dates), BACKTEST_CFG["leakage_audit_weeks"])]
    df_audit_in = df_rebal[df_rebal["ticker"].isin(audit_tickers) & df_rebal["date"].isin(audit_dates)].copy()
    logger.info(f"4/4 运行实名 vs 匿名大模型品牌记忆偏见实验 ({len(df_audit_in)} 个配对样本)...")
    df_real = run_panel(df_audit_in, "AUDIT_RealName", "实名记忆偏见对照实验", 84, 94)

    # --- 组合回测与 6 组消融对比 ---
    update_state("stage4", "in_progress", 95, "正在计算 6 组消融回测净值、记忆偏见统计与显著性检验...")
    panel_b3 = pd.merge(df_rebal, df_b3[["date", "ticker", "stance", "conviction", "expected_ret_5d", "risk_flag"]], on=["date", "ticker"])
    panel_m1 = pd.merge(df_rebal, df_m1[["date", "ticker", "stance", "conviction", "expected_ret_5d", "risk_flag"]], on=["date", "ticker"])
    panel_m2 = pd.merge(df_rebal, df_m2[["date", "ticker", "route_tier", "stance", "conviction", "expected_ret_5d", "risk_flag", "bull_argument", "bear_argument", "judge_rationale"]], on=["date", "ticker"])

    def w_equal(sub):
        n = len(sub)
        return {tk: 1.0 / n for tk in sub["ticker"]}

    def w_classic_mom(sub):
        s = sub.copy()
        s["sc"] = s["ret_20d_past"] * 100.0 + 0.5 * s["macd_hist_pct"] - 0.03 * (s["rsi_14"] - 50.0).abs()
        top5 = s.sort_values("sc", ascending=False).head(5)
        return {tk: 0.20 for tk in top5["ticker"]}

    def w_kronos_only(sub):
        s = sub.copy()
        s["sc"] = s["mu_5d"] / (s["sigma_5d"] + 0.01) + 0.25 * s["cvar_5pct_5d"]
        top5 = s.sort_values("sc", ascending=False).head(5)
        return {tk: 0.20 for tk in top5["ticker"]}

    def w_agent_top5(sub):
        buys = sub[sub["conviction"] > 0.0].sort_values("conviction", ascending=False).head(5)
        if buys.empty:
            buys = sub.sort_values("conviction", ascending=False).head(3)
        k = len(buys)
        return {tk: 1.0 / k for tk in buys["ticker"]} if k > 0 else {}

    cbps = BACKTEST_CFG["cost_bps"]
    ablation_metrics = {}
    nav_frames = {}

    ablation_metrics["B1a_20股等权买入持有"], nav_frames["B1a_20股等权买入持有"] = run_unified_backtest(df_rebal, w_equal, cost_bps=cbps, buy_and_hold=True)
    ablation_metrics["B1b_传统技术指标动量"], nav_frames["B1b_传统技术指标动量"] = run_unified_backtest(df_rebal, w_classic_mom, cost_bps=cbps)
    ablation_metrics["B2_仅Kronos概率选股"], nav_frames["B2_仅Kronos概率选股"] = run_unified_backtest(df_rebal, w_kronos_only, cost_bps=cbps)
    ablation_metrics["B3_原版TradingAgents"], nav_frames["B3_原版TradingAgents"] = run_unified_backtest(panel_b3, w_agent_top5, cost_bps=cbps)
    ablation_metrics["M1_简单拼接均值预测"], nav_frames["M1_简单拼接均值预测"] = run_unified_backtest(panel_m1, w_agent_top5, cost_bps=cbps)
    ablation_metrics["M2_融合策略(Ours)"], nav_frames["M2_融合策略(Ours)"] = run_unified_backtest(
        panel_m2, lambda sub: compute_dynamic_risk_weights(sub, BACKTEST_CFG), cost_bps=cbps
    )

    df_ab = pd.DataFrame(ablation_metrics).T.reset_index().rename(columns={"index": "策略名称"})
    df_ab.to_csv(OUTPUT_DIR / "ablation_6strategies_metrics.csv", index=False, encoding="utf-8-sig")

    nav_exp = pd.DataFrame({"date": nav_frames["M2_融合策略(Ours)"]["date"]})
    for k, v in nav_frames.items():
        nav_exp[f"nav_{k}"] = v["nav"].values
        nav_exp[f"dd_{k}"] = v["drawdown"].values
        nav_exp[f"ret_{k}"] = v["net_ret"].values
    nav_exp.to_parquet(OUTPUT_DIR / "ablation_nav_curves.parquet", index=False)

    # 统计显著性检验
    r_ours = nav_frames["M2_融合策略(Ours)"]["net_ret"].iloc[1:].values
    sig_rows = []
    for bname in ["B1a_20股等权买入持有", "B2_仅Kronos概率选股", "B3_原版TradingAgents", "M1_简单拼接均值预测"]:
        r_b = nav_frames[bname]["net_ret"].iloc[1:].values
        res_s = significance_tests(r_ours, r_b)
        sig_rows.append({"对比基线": f"融合策略(M2) vs. {bname}", **res_s})
    df_sig_test = pd.DataFrame(sig_rows)
    df_sig_test.to_csv(OUTPUT_DIR / "statistical_significance_tests.csv", index=False, encoding="utf-8-sig")

    # 分级调用算力节省统计
    tier_cnts = df_m2["route_tier"].value_counts().to_dict()
    n_tot_m2 = len(df_m2)
    n_pro = int(tier_cnts.get("DEEP_DEBATE_PRO", 0))
    n_flash = int(tier_cnts.get("FAST_FLASH", 0))
    actual_calls = n_flash * 1 + n_pro * 3
    full_debate_calls = n_tot_m2 * 3
    saved_pct = round((1.0 - actual_calls / max(full_debate_calls, 1)) * 100.0, 2)

    routing_stats = {
        "flash_model": flash_model,
        "pro_model": pro_model,
        "total_cross_sectional_decisions": n_tot_m2,
        "fast_flash_count": n_flash,
        "deep_debate_pro_count": n_pro,
        "deep_debate_trigger_pct": round(100.0 * n_pro / max(n_tot_m2, 1), 2),
        "actual_api_calls": actual_calls,
        "unrouted_full_debate_calls": full_debate_calls,
        "api_call_reduction_pct": saved_pct,
        "total_prompt_tokens": int(df_m2["prompt_tokens"].sum()),
        "total_completion_tokens": int(df_m2["completion_tokens"].sum()),
    }
    (OUTPUT_DIR / "routing_efficiency.json").write_text(json.dumps(routing_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    # 实名 vs 匿名记忆偏见对比
    df_leak = pd.merge(
        df_m2[["date", "ticker", "anon_ticker", "conviction", "stance"]],
        df_real[["date", "ticker", "conviction", "stance"]],
        on=["date", "ticker"],
        suffixes=("_anon", "_real"),
    )
    df_leak["conviction_shift_real_minus_anon"] = df_leak["conviction_real"] - df_leak["conviction_anon"]
    df_leak["stance_flipped"] = (df_leak["stance_real"] != df_leak["stance_anon"]).astype(int)

    leak_by_tk = df_leak.groupby("ticker").agg(
        匿名平均置信度=("conviction_anon", "mean"),
        实名平均置信度=("conviction_real", "mean"),
        实名偏见偏移量=("conviction_shift_real_minus_anon", "mean"),
        平均绝对偏移=("conviction_shift_real_minus_anon", lambda s: float(np.mean(np.abs(s)))),
        决策立场翻转率=("stance_flipped", "mean"),
    ).reset_index().sort_values("实名偏见偏移量", ascending=False)
    leak_by_tk.to_csv(OUTPUT_DIR / "memory_bias_real_vs_anon.csv", index=False, encoding="utf-8-sig")

    # 筛选典型多空辩论成功案例供 PPT 展示
    deep_c = panel_m2[panel_m2["route_tier"] == "DEEP_DEBATE_PRO"].copy()
    deep_c["impact_score"] = np.where(
        (deep_c["stance"].isin(["AVOID", "HOLD"])) & (deep_c["exec_open_ret_5d"] < -0.025),
        -deep_c["exec_open_ret_5d"],
        np.where((deep_c["stance"] == "BUY") & (deep_c["exec_open_ret_5d"] > 0.025), deep_c["exec_open_ret_5d"], 0.0),
    )
    top_cases = []
    for _, r in deep_c.sort_values("impact_score", ascending=False).head(6).iterrows():
        top_cases.append({
            "date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
            "ticker": r["ticker"],
            "anon_ticker": r["anon_ticker"],
            "mu_5d_pct": round(float(r["mu_5d"]) * 100, 2),
            "sigma_5d_pct": round(float(r["sigma_5d"]) * 100, 2),
            "cvar_5_pct": round(float(r["cvar_5pct_5d"]) * 100, 2),
            "p_win_pct": round(float(r["p_win_5d"]) * 100, 1),
            "stance": r["stance"],
            "conviction": round(float(r["conviction"]), 2),
            "risk_flag": r["risk_flag"],
            "exec_ret_5d_pct": round(float(r["exec_open_ret_5d"]) * 100, 2),
            "bull_argument": r["bull_argument"],
            "bear_argument": r["bear_argument"],
            "judge_rationale": r["judge_rationale"],
        })
    (OUTPUT_DIR / "top_debate_cases.json").write_text(json.dumps(top_cases, indent=2, ensure_ascii=False), encoding="utf-8")

    # 绘制图 5：6 组消融策略净值曲线与水下回撤双联图
    plt = configure_chinese_matplotlib()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 6.2), dpi=300, gridspec_kw={"height_ratios": [2.1, 1.0]}, sharex=True)
    style_map = {
        "B1a_20股等权买入持有": ("#64748b", "--", 1.6),
        "B1b_传统技术指标动量": ("#94a3b8", ":", 1.5),
        "B2_仅Kronos概率选股": ("#2563eb", "-.", 1.9),
        "B3_原版TradingAgents": ("#d97706", "--", 1.9),
        "M1_简单拼接均值预测": ("#9333ea", ":", 1.9),
        "M2_融合策略(Ours)": ("#16a34a", "-", 2.7),
    }
    for key, (col, ls, lw) in style_map.items():
        m = ablation_metrics[key]
        tr = nav_frames[key]
        lbl = f"{key} (年化={m['年化收益率']*100:.1f}%, Sharpe={m['夏普比率']:.2f}, 最大回撤={m['最大回撤']*100:.1f}%)"
        ax1.plot(tr["date"], tr["nav"], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax2.plot(tr["date"], tr["drawdown"] * 100.0, color=col, linestyle=ls, linewidth=max(1.2, lw - 0.5))
        if key == "M2_融合策略(Ours)":
            ax2.fill_between(tr["date"], tr["drawdown"] * 100.0, 0.0, color=col, alpha=0.14)

    ax1.set_title("样本外盲测 (2026.04 - 2026.11)：六组消融策略净值与回撤对比 (T+1 开盘成交, 扣 15bps)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("组合累计净值")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, loc="best", fontsize=8.4)
    ax2.set_ylabel("水下回撤 (%)")
    ax2.set_xlabel("调仓结算日期")
    ax2.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig05_ablation_nav_and_drawdown.png", dpi=300)
    plt.close(fig)

    # 绘制图 6：实名 vs 匿名大模型品牌记忆偏见 + 分级调用算力节省
    fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(9.8, 4.1), dpi=300)
    leak_sorted = leak_by_tk.sort_values("实名偏见偏移量", ascending=True)
    bcols = ["#dc2626" if v > 0 else "#2563eb" for v in leak_sorted["实名偏见偏移量"]]
    bx1.barh(leak_sorted["ticker"], leak_sorted["实名偏见偏移量"], color=bcols, alpha=0.85)
    bx1.axvline(0.0, color="#1e293b", linewidth=1.0)
    bx1.set_title("实名 vs. 匿名输入的大模型品牌记忆偏见 (置信度差值)", fontsize=10.5, fontweight="bold")
    bx1.set_xlabel("平均置信度偏移 (实名 - 匿名)")
    bx1.grid(True, axis="x", linestyle=":", alpha=0.5)

    bars = bx2.bar(
        ["全量三步多空辩论\n(无分级调用)", "按信号分歧分级调用\n(本文方案)"],
        [full_debate_calls, actual_calls],
        color=["#94a3b8", "#2563eb"], width=0.50,
    )
    for b in bars:
        bx2.text(b.get_x() + b.get_width() / 2, b.get_height() + max(12, full_debate_calls * 0.015),
                 f"{int(b.get_height())} 次", ha="center", fontsize=9.5, fontweight="bold")
    bx2.set_title(f"分级调用机制的 API 调用次数对比 (节省 {saved_pct:.1f}%)", fontsize=10.5, fontweight="bold")
    bx2.set_ylabel("大模型 API 总调用次数")
    bx2.set_ylim(0, full_debate_calls * 1.15)
    bx2.grid(True, axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig06_memory_bias_and_api_savings.png", dpi=300)
    plt.close(fig)

    try:
        from src.render_neurips_figures import render_fig05_ablation_nav, render_fig06_bias_and_cost
        render_fig05_ablation_nav()
        render_fig06_bias_and_cost()
    except Exception as _e:
        logger.warning(f"NeurIPS English figure refresh warning: {_e}")

    m_ours = ablation_metrics["M2_融合策略(Ours)"]
    logger.info(
        f"阶段 4 完成！融合策略(M2) 累计收益={m_ours['累计收益率']*100:+.2f}%, "
        f"Sharpe={m_ours['夏普比率']:.2f}, 最大回撤={m_ours['最大回撤']*100:.2f}%, API 调用节省={saved_pct:.1f}%"
    )
    update_state(
        stage_id="stage4", stage_status="done", stage_progress=100,
        stage_detail=f"6组消融回测完成 | 融合策略 Sharpe={m_ours['夏普比率']:.2f}, 节省调用 {saved_pct:.1f}%",
        metrics_patch={
            "融合策略累计收益": f"{m_ours['累计收益率']*100:+.2f}%",
            "融合策略年化夏普率": f"{m_ours['夏普比率']:.2f}",
            "融合策略最大回撤": f"{m_ours['最大回撤']*100:.2f}%",
            "分级调用算力节省": f"-{saved_pct:.1f}% 调用次数",
        },
        deliverable="ablation_6strategies_metrics.csv",
    )


if __name__ == "__main__":
    run_stage4(wait_for_key=True)
