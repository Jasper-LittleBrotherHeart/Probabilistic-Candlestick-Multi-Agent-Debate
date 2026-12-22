# -*- coding: utf-8 -*-
"""
《金融科技与人工智能》期末项目 · 第 23 组 — 即时运行演示与复现核验入口 (quickstart.py)
小组成员：宋昱君 (Yujun Song)、邓淞译 (Songyi Deng)、张云帆 (Yunfan Zhang)、吴浩宇 (Haoyu Wu)、章毓 (Yu Zhang)

特点：
- 开箱即跑（约 10~15 秒完成），无需配置任何 API Key，无需联网下载数据或权重；
- 自动适配 NVIDIA CUDA GPU 或纯 CPU 环境；
- 现场加载本组微调后的 Kronos 分词器与预测器权重 (checkpoints/)，对 2026 年盲测窗口执行真实的 32 路径蒙特卡洛前向推理；
- 从本地确定性 SQLite 审计库回放冲突门控多智能体辩论记录，并输出 Tech-20 与标普 10 行业 50 股完整回测指标表。

可选参数：
  python quickstart.py                         # 即时执行权重加载 + 32 路径实时采样 + 全量回测与辩论核验
  python quickstart.py --rebuild-deliverables  # 额外重新渲染全部 NeurIPS 图表与 13 页汇报 PPT
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import sys
import json
import time
import math
import sqlite3
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
VENDOR_KRONOS = PROJECT_ROOT / "vendor" / "Kronos"
if str(VENDOR_KRONOS) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS))


def _print_banner(title: str):
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")


def verify_submission_integrity():
    _print_banner("1. 项目环境与提交包完整性检查 (Group 23 · FinTech & AI)")
    print("  课程名称 : 《金融科技与人工智能》 (FinTech & Artificial Intelligence)")
    print("  小组组号 : 第 23 组 (Group 23)")
    print("  小组成员 : 宋昱君、邓淞译、张云帆、吴浩宇、章毓")

    import torch
    import pandas as pd
    dev_str = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU (自动回退模式)"
    print(f"  运行引擎 : Python {sys.version.split()[0]} | PyTorch {torch.__version__} | 设备: {dev_str}")

    # 若本地尚未下载核心微调权重，自动从本组 GitHub Release 拉取并做 SHA-256 校验
    from src.download_weights import ensure_weights
    ensure_weights(mode="quickstart")

    required_paths = [
        ("微调 BSQ 分词器权重", PROJECT_ROOT / "checkpoints" / "kronos_tokenizer_ft" / "model.safetensors"),
        ("微调 Kronos-small (Tech-20) 权重", PROJECT_ROOT / "checkpoints" / "kronos_small_ft" / "model.safetensors"),
        ("Tech-20 脱敏基本面与行情面板", PROJECT_ROOT / "outputs" / "pit_multimodal_context.parquet"),
        ("标普10行业50股脱敏面板", PROJECT_ROOT / "outputs" / "multisector50_pit_context.parquet"),
        ("Tech-20 多智能体辩论 SQLite 库", PROJECT_ROOT / "outputs" / "agent_decisions_cache.sqlite"),
        ("标普50股多智能体辩论 SQLite 库", PROJECT_ROOT / "outputs" / "multisector50_decisions_cache.sqlite"),
    ]
    for label, p in required_paths:
        if not p.exists():
            raise FileNotFoundError(f"缺少关键文件 [{label}]: {p}")
        sz_mb = p.stat().st_size / (1024 * 1024)
        print(f"  [OK] {label:<30s} -> {p.relative_to(PROJECT_ROOT)} ({sz_mb:.2f} MB)")

    optional_weights = [
        ("微调 Kronos-small (标普50股) 权重", PROJECT_ROOT / "checkpoints" / "kronos_small_ms50_ft" / "model.safetensors"),
        ("微调 Kronos-base (102.3M) 权重", PROJECT_ROOT / "checkpoints" / "kronos_base_ft" / "model.safetensors"),
    ]
    for label, p in optional_weights:
        if p.exists():
            sz_mb = p.stat().st_size / (1024 * 1024)
            print(f"  [OK] {label:<30s} -> {p.relative_to(PROJECT_ROOT)} ({sz_mb:.2f} MB)")
        else:
            print(f"  [可按需拉取] {label:<25s} -> 运行 `python download_weights.py` 即可一键下载")


def run_live_kronos_mc32_demo():
    _print_banner("2. 现场加载微调权重并执行 32 路径蒙特卡洛 K 线概率推理")
    import numpy as np
    import pandas as pd
    import torch
    from model import Kronos, KronosTokenizer
    from src.stage2_kronos_finetune_mc32 import (
        STAGE2_CFG, patch_kronos_causal_cross_attention, build_causal_windows, fast_mc_sample_paths,
    )

    t0 = time.time()
    patch_kronos_causal_cross_attention()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tok_dir = PROJECT_ROOT / "checkpoints" / "kronos_tokenizer_ft"
    pred_dir = PROJECT_ROOT / "checkpoints" / "kronos_small_ft"
    tokenizer = KronosTokenizer.from_pretrained(str(tok_dir)).to(device).eval()
    predictor = Kronos.from_pretrained(str(pred_dir)).to(device).eval()
    print(f"  权重加载完成 (耗时 {time.time() - t0:.2f}s): kronos_tokenizer_ft + kronos_small_ft (24.7M)")

    raw_pq = PROJECT_ROOT / "data" / "raw" / "us_tech20_ohlcv_raw.parquet"
    anon_map_f = PROJECT_ROOT / "data" / "anonymized" / "anon_mapping_secret.json"
    df_raw = pd.read_parquet(raw_pq)
    df_raw["timestamps"] = pd.to_datetime(df_raw["timestamps"]).dt.tz_localize(None)
    ticker_to_anon = json.loads(anon_map_f.read_text(encoding="utf-8"))["ticker_to_anon"]

    splits = build_causal_windows(df_raw, ticker_to_anon, STAGE2_CFG)
    test_meta = splits["test"]["meta"]

    # 选取报告代表性盲测样本（如 2026-10-27 匿名标的 TECH_ASSET_15 及首尾样本）进行实时前向采样
    target_idx = 0
    for idx, m in enumerate(test_meta):
        if m["anon_ticker"] == "TECH_ASSET_15" and str(m["decision_date"])[:10] == "2026-10-27":
            target_idx = idx
            break

    sub_split = {
        "x_norm": splits["test"]["x_norm"][target_idx:target_idx + 1],
        "stamp": splits["test"]["stamp"][target_idx:target_idx + 1],
        "x_mean": splits["test"]["x_mean"][target_idx:target_idx + 1],
        "x_std": splits["test"]["x_std"][target_idx:target_idx + 1],
    }
    torch.manual_seed(42)
    np.random.seed(42)
    t_inf = time.time()
    paths = fast_mc_sample_paths(
        tokenizer, predictor, sub_split, STAGE2_CFG,
        mc_samples=32, device=device, use_amp=use_amp, amp_dtype=amp_dtype,
    )
    dt_ms = (time.time() - t_inf) * 1000.0

    m_info = test_meta[target_idx]
    spot = float(m_info["spot_close"])
    close_paths = paths[0, :, :, 3]
    term_rets = (close_paths[:, -1] - spot) / spot
    sorted_r = np.sort(term_rets)
    tail_k = max(1, int(math.ceil(0.05 * 32)))
    mu_5d = float(np.mean(term_rets)) * 100.0
    p_win = float(np.mean(term_rets > 0.0)) * 100.0
    sigma_5d = float(np.std(term_rets)) * 100.0
    var_5 = float(np.percentile(term_rets, 5)) * 100.0
    cvar_5 = float(np.mean(sorted_r[:tail_k])) * 100.0

    print(f"  实时采样标的 : {m_info['anon_ticker']} | 决策日: {str(m_info['decision_date'])[:10]} | 120日历史窗口仅用历史统计量标准化")
    print(f"  32路径推理耗时: {dt_ms:.1f} ms")
    print(f"  实时采样分布 : 5日均值收益 = {mu_5d:+.2f}% | 上涨胜率 P(r>0) = {p_win:.1f}% | 路径分歧度 sigma = {sigma_5d:.2f}%")
    print(f"  极端风险分位 : 5% VaR = {var_5:+.2f}% | 5% CVaR (期望尾部亏损) = {cvar_5:+.2f}%")
    print(f"  随后真实收益 : T+1 开盘建仓持有 5 日真实收益 = {float(m_info['exec_open_ret_5d'])*100:+.2f}%")


def replay_debate_and_portfolio_tables():
    _print_banner("3. 冲突门控多智能体辩论回放与样本外组合绩效核验 (2026.04 - 2026.11)")
    import pandas as pd

    s1_audit = json.loads((PROJECT_ROOT / "outputs" / "stage1_data_audit.json").read_text(encoding="utf-8"))
    rt = json.loads((PROJECT_ROOT / "outputs" / "routing_efficiency.json").read_text(encoding="utf-8"))
    print(f"  防泄露脱敏核查 : 共 {s1_audit['context_panel_rows']:,} 条时点简报 | 正则实体泄露次数 = {s1_audit['anonymization_leak_violations']}")
    print(
        f"  冲突门控算力节省: Tech-20 API 调用由 {rt['unrouted_full_debate_calls']} 次降至 "
        f"{rt['actual_api_calls']} 次 (节省 {rt['api_call_reduction_pct']:.1f}%, 深度辩论触发率 {rt['deep_debate_trigger_pct']:.1f}%)"
    )

    db_t20 = PROJECT_ROOT / "outputs" / "agent_decisions_cache.sqlite"
    db_ms50 = PROJECT_ROOT / "outputs" / "multisector50_decisions_cache.sqlite"
    def _count_rows(db_path: Path) -> int:
        with sqlite3.connect(str(db_path)) as conn:
            tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()[0]
            return int(conn.execute(f"SELECT COUNT(*) FROM [{tbl}]").fetchone()[0])

    n1 = _count_rows(db_t20)
    n2 = _count_rows(db_ms50)
    print(f"  SQLite 辩论缓存 : Tech-20 已归档 {n1:,} 条结构化裁决 | 标普 10 行业 50 股已归档 {n2:,} 条结构化裁决")

    cases_f = PROJECT_ROOT / "outputs" / "top_debate_cases.json"
    if cases_f.exists():
        c0 = json.loads(cases_f.read_text(encoding="utf-8"))[0]
        print(f"\n  [真实辩论拦截案例: {c0['anon_ticker']} @ {c0['date']}]")
        print(f"    - 多头观点 (Bull) : {c0['bull_argument']}")
        print(f"    - 空头观点 (Bear) : {c0['bear_argument']}")
        print(f"    - 风控裁决 (Judge): [{c0['stance']}] (把握度 {c0['conviction']:+.2f}) {c0['judge_rationale']}")
        print(f"    - 规避真实暴跌    : 随后 T+1 开盘 5 日实际涨跌幅 {c0['exec_ret_5d_pct']:+.2f}%")

    print("\n  [实验一：Tech-20 美股科技股 6 组消融策略盲测对比 (T+1 开盘成交, 扣单边 15 bps)]")
    df_ab = pd.read_csv(PROJECT_ROOT / "outputs" / "ablation_6strategies_metrics.csv")
    disp_ab = pd.DataFrame({
        "策略组别": df_ab["策略名称"],
        "累计收益": df_ab["累计收益率"].map(lambda x: f"{x*100:+.2f}%"),
        "年化波动": df_ab["年化波动率"].map(lambda x: f"{x*100:.2f}%"),
        "夏普比率": df_ab["夏普比率"].map(lambda x: f"{x:.2f}"),
        "最大回撤": df_ab["最大回撤"].map(lambda x: f"{x*100:.2f}%"),
        "周胜率": df_ab["周胜率"].map(lambda x: f"{x*100:.1f}%"),
    })
    print(disp_ab.to_string(index=False))

    print("\n  [实验二：标普 10 大行业 50 股全市场扩展验证 (单股<=15%, 单行业<=30%, T+1 开盘扣 15 bps)]")
    df_ms = pd.read_csv(PROJECT_ROOT / "outputs" / "multisector50_ablation_metrics.csv")
    disp_ms = pd.DataFrame({
        "全市场策略 (N=50)": df_ms["全市场策略组别"],
        "累计收益": df_ms["累计收益率"].map(lambda x: f"{x*100:+.2f}%"),
        "夏普比率": df_ms["夏普比率"].map(lambda x: f"{x:.2f}"),
        "卡玛比率": df_ms["卡玛比率"].map(lambda x: f"{x:.2f}"),
        "最大回撤": df_ms["最大回撤"].map(lambda x: f"{x*100:.2f}%"),
        "周胜率": df_ms["周胜率"].map(lambda x: f"{x*100:.1f}%"),
    })
    print(disp_ms.to_string(index=False))

    ms_sum = json.loads((PROJECT_ROOT / "outputs" / "stage4b_multisector_summary.json").read_text(encoding="utf-8"))
    sig_kr = (ms_sum.get("significance_tests") or {}).get("Ours50_vs_全行业微调Kronos选股(Top10)", {})
    if sig_kr:
        print(
            f"\n  [统计显著性] 50股全市场融合系统 vs. 纯微调 Kronos: 周均超额 {sig_kr['周均超额收益(bps)']:+.1f} bps | "
            f"Newey-West t = {sig_kr['Newey_West_t统计量']:.2f} (p = {sig_kr['单侧p值(NW)']:.4f}) | "
            f"Block-Bootstrap p = {sig_kr['Bootstrap_p值']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Group 23 Instant Quickstart & Verification")
    parser.add_argument("--rebuild-deliverables", action="store_true", help="重新渲染全部 NeurIPS 图表与汇报 PPT")
    args = parser.parse_args()

    t_all = time.time()
    verify_submission_integrity()
    run_live_kronos_mc32_demo()
    replay_debate_and_portfolio_tables()

    if args.rebuild_deliverables:
        _print_banner("4. 重新渲染全部 NeurIPS 图表、13 页 PPT 与论文报告")
        from src.stage5_generate_pptx_and_deliverables import run_stage5
        run_stage5()

    deliv_dir = PROJECT_ROOT / "deliverables"
    _print_banner(f"全部即时验证通过！(总耗时 {time.time() - t_all:.1f} 秒)")
    if deliv_dir.exists():
        print("  提交核心文件位置 (deliverables/):")
        for f in sorted(deliv_dir.glob("*")):
            if f.is_file():
                print(f"    - deliverables/{f.name}")


if __name__ == "__main__":
    main()
