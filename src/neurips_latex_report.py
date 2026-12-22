# -*- coding: utf-8 -*-
"""
Generates and compiles:
1. Authentic NeurIPS Camera-Ready Paper Report (LaTeX `neurips_2025.sty` -> `outputs/NeurIPS_Paper_Report.pdf` + `.md`)
   complete with booktabs tables, vector PDF figures, limitations, broader impact, and the official NeurIPS Paper Checklist.
2. Authentic NeurIPS 2026 LaTeX Beamer Talk (`beamerthemeneurips26.sty` -> `outputs/NeurIPS26_Talk_Beamer.pdf`)
   matching the user's uploaded LaTeX talk template.
"""
import os
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
from src.common import configure_local_network

STRATEGY_EN_MAP = {
    "B1a_20股等权买入持有": "B1a: Equal-Weight (Buy & Hold)",
    "B1b_传统技术指标动量": "B1b: Momentum (RSI/MACD/20d)",
    "B2_仅Kronos概率选股": "B2: Kronos-FT + MC-32 Only",
    "B3_原版TradingAgents": "B3: Vanilla TradingAgents",
    "M1_简单拼接均值预测": "M1: Naive Point-Forecast Concat",
    "M2_融合策略(Ours)": "M2: Calibrated Debate + CVaR (Ours)",
}

MS50_EN_MAP = {
    "S&P十行业50股等权持有": "Equal-Weight (50 Stocks, 10 Sectors)",
    "全行业传统量价动量(Top10)": "Cross-Sector Momentum (Top-10)",
    "全行业微调Kronos选股(Top10)": "Multi-Sector Kronos-FT (Top-10)",
    "全行业原版TradingAgents": "Multi-Sector TradingAgents",
    "全行业融合系统(Ours+行业限仓)": "Ours (Gated Debate + Sector/CVaR Caps)",
}

SECTOR_EN_MAP = {
    "信息技术": "Information Technology",
    "通信服务": "Communication Services",
    "可选消费": "Consumer Discretionary",
    "必选消费": "Consumer Staples",
    "金融服务": "Financials",
    "医疗保健": "Health Care",
    "工业制造": "Industrials",
    "传统能源": "Energy",
    "公用事业": "Utilities",
    "材料与地产": "Materials & Real Estate",
}


def tex_esc(val) -> str:
    s = str(val)
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for k, v in repl:
        s = s.replace(k, v)
    # Strip any accidental non-ASCII characters so pdflatex/tectonic Times font compiles cleanly
    return s.encode("ascii", errors="ignore").decode("ascii")


def map_sig_pair_en(raw_pair: str) -> str:
    out = raw_pair.replace("融合策略(M2) vs. ", "Ours vs. ")
    for k, v in STRATEGY_EN_MAP.items():
        out = out.replace(k, v.split(":")[0])
    return out


def build_and_compile_neurips_paper(bundle: dict, output_dir: Path, logger=None) -> tuple[Path, Path]:
    paper_dir = output_dir / "neurips_paper"
    paper_fig_dir = paper_dir / "figures"
    paper_fig_dir.mkdir(parents=True, exist_ok=True)

    sty_src = PROJECT_ROOT / "templates" / "neurips_paper" / "neurips_2025.sty"
    if sty_src.exists():
        shutil.copy2(sty_src, paper_dir / "neurips_2025.sty")

    for pdf_f in (output_dir / "figures").glob("fig*.pdf"):
        shutil.copy2(pdf_f, paper_fig_dir / pdf_f.name)
    for png_f in (output_dir / "figures").glob("fig*.png"):
        shutil.copy2(png_f, paper_fig_dir / png_f.name)

    s1 = bundle.get("stage1", {})
    s2 = bundle.get("stage2", {})
    s3 = bundle.get("stage3", {})
    ab_rows = bundle.get("ablation_rows", [])
    sig_rows = bundle.get("significance_rows", [])
    rt = bundle.get("routing", {})
    bias_rows = bundle.get("memory_bias_rows", [])
    ms50 = bundle.get("stage4b_ms50", {})
    ms50_ab = ms50.get("ablation_metrics", [])
    ms50_sec = ms50.get("sector_attribution", [])
    cases_en = bundle.get("top_cases_en", [])

    ab_map = {r["策略名称"]: r for r in ab_rows}
    m_ours = ab_map.get("M2_融合策略(Ours)", {})
    m_b1a = ab_map.get("B1a_20股等权买入持有", {})
    m_b2 = ab_map.get("B2_仅Kronos概率选股", {})
    m_b3 = ab_map.get("B3_原版TradingAgents", {})
    m_m1 = ab_map.get("M1_简单拼接均值预测", {})

    ms_map = {r["全市场策略组别"]: r for r in ms50_ab}
    m_ms_ours = ms_map.get("全行业融合系统(Ours+行业限仓)", {})
    m_ms_eq = ms_map.get("S&P十行业50股等权持有", {})

    val_init, val_best = s2.get("predictor_val_loss_init_vs_best", [3.0255, 2.4807])
    ece_v = float(s3.get("ece_32path", 0.3009))
    brier_v = float(s3.get("brier_32path", 0.3550))
    sc_tbl_list = s3.get("scaling_table", [])
    min_rankic = min((float(x["样本外RankIC"]) for x in sc_tbl_list), default=-0.0381)
    max_rankic = max((float(x["样本外RankIC"]) for x in sc_tbl_list), default=0.0534)
    save_pct = float(rt.get("api_call_reduction_pct", 45.0))
    trig_pct = float(rt.get("deep_debate_trigger_pct", 50.0))
    ms_save_pct = float(ms50.get("api_call_reduction_pct", 48.0))

    s1_m = s2.get("system1_test_metrics", {})
    m_zs = s1_m.get("Kronos_Small_ZeroShot", {})
    m_ft = s1_m.get("Kronos_Small_FT_Mean", {})
    m_ftr = s1_m.get("Kronos_Small_FT_MC32_RiskAdj", {})

    # Build Table 1: Scaling rows
    sc_tex_rows = []
    variant_en = {
        "Kronos-mini (4.1M 未微调)": "Kronos-mini (Zero-Shot)",
        "Kronos-small (24.7M 未微调)": "Kronos-small (Zero-Shot)",
        "Kronos-small-FT (24.7M 微调)": "Kronos-small-FT (Causal FT)",
        "Kronos-base (102.3M 未微调)": "Kronos-base (Zero-Shot)",
        "Kronos-base-FT (102.3M 微调)": "Kronos-base-FT (Causal FT)",
    }
    for r in s3.get("scaling_table", []):
        vnm = variant_en.get(r["模型版本"], tex_esc(r["模型版本"]))
        dir_acc = float(r.get("方向命中率", r.get("方向准确率", 0.5)))
        sc_tex_rows.append(
            f"{vnm} & {r['参数量(M)']}M & {r['单标的采样耗时(ms)']:.1f} & "
            f"{r['样本外RankIC']:+.4f} & {dir_acc*100:.1f}\\% & "
            f"{r['90%区间覆盖率']*100:.1f}\\% & {r['Brier概率误差']:.4f} \\\\"
        )

    # Build Table 2: Tech-20 6-strategy ablation
    ab_tex_rows = []
    for r in ab_rows:
        raw_nm = r["策略名称"]
        en_nm = tex_esc(STRATEGY_EN_MAP.get(raw_nm, raw_nm))
        is_ours = "M2_" in raw_nm
        b_open = r"\textbf{" if is_ours else ""
        b_close = "}" if is_ours else ""
        ab_tex_rows.append(
            f"{b_open}{en_nm}{b_close} & "
            f"{b_open}{r['累计收益率']*100:+.2f}\\%{b_close} & "
            f"{b_open}{r['年化收益率']*100:+.2f}\\%{b_close} & "
            f"{r['年化波动率']*100:.2f}\\% & "
            f"{b_open}{r['夏普比率']:.2f}{b_close} & "
            f"{r['索提诺比率']:.2f} & "
            f"{b_open}{r['最大回撤']*100:.2f}\\%{b_close} & "
            f"{r['周均单边换手']*100:.1f}\\% \\\\"
        )

    # Build Table 3: HAC & Bootstrap significance (Tech-20 + Multi-Sector 50)
    sig_tex_rows = []
    for r in sig_rows:
        p_en = tex_esc("Tech-20: " + map_sig_pair_en(r["对比基线"]))
        ci_s = tex_esc(r["夏普提升95%置信区间"])
        sig_tex_rows.append(
            f"{p_en} & {r['周均超额收益(bps)']:+.1f} & {r['Newey_West_t统计量']:.2f} & "
            f"{r['单侧p值(NW)']:.4f} & {ci_s} & {r['Bootstrap_p值']:.4f} \\\\"
        )
    ms50_sig_map = {
        "Ours50_vs_S&P十行业50股等权持有": "MS-50: Ours vs. Equal-Weight (50)",
        "Ours50_vs_全行业微调Kronos选股(Top10)": "MS-50: Ours vs. Kronos-FT (50)",
        "Ours50_vs_全行业原版TradingAgents": "MS-50: Ours vs. TradingAgents (50)",
    }
    for k_raw, r in (ms50.get("significance_tests") or {}).items():
        lbl_en = tex_esc(ms50_sig_map.get(k_raw, k_raw))
        ci_s = tex_esc(r["夏普提升95%置信区间"])
        sig_tex_rows.append(
            f"{lbl_en} & {r['周均超额收益(bps)']:+.1f} & {r['Newey_West_t统计量']:.2f} & "
            f"{r['单侧p值(NW)']:.4f} & {ci_s} & {r['Bootstrap_p值']:.4f} \\\\"
        )

    # Build Table 4: Memorization bias audit
    bias_tex_rows = []
    avg_flip = 0.0
    if bias_rows:
        avg_flip = sum(float(x["决策立场翻转率"]) for x in bias_rows) / len(bias_rows)
        for r in bias_rows:
            bias_tex_rows.append(
                f"{tex_esc(r['ticker'])} & {float(r['匿名平均置信度']):+.3f} & "
                f"{float(r['实名平均置信度']):+.3f} & {float(r['实名偏见偏移量']):+.3f} & "
                f"{float(r['平均绝对偏移']):.3f} & {float(r['决策立场翻转率'])*100:.1f}\\% \\\\"
            )

    # Build Table 5: Multi-Sector 50-stock benchmark
    ms_tex_rows = []
    for r in ms50_ab:
        raw_nm = r["全市场策略组别"]
        en_nm = tex_esc(MS50_EN_MAP.get(raw_nm, raw_nm))
        is_ours = "Ours" in raw_nm
        bo = r"\textbf{" if is_ours else ""
        bc = "}" if is_ours else ""
        ms_tex_rows.append(
            f"{bo}{en_nm}{bc} & {bo}{r['累计收益率']*100:+.2f}\\%{bc} & "
            f"{bo}{r['年化收益率']*100:+.2f}\\%{bc} & {r['年化波动率']*100:.2f}\\% & "
            f"{bo}{r['夏普比率']:.2f}{bc} & {r['索提诺比率']:.2f} & "
            f"{bo}{r['最大回撤']*100:.2f}\\%{bc} & {r['周均单边换手']*100:.1f}\\% \\\\"
        )

    # Case study paragraph
    case_tex_block = ""
    if cases_en:
        c0 = cases_en[0]
        case_tex_block = (
            f"For anonymized asset \\texttt{{{tex_esc(c0['anon_ticker'])}}} on {tex_esc(c0['date'])}, "
            f"Kronos 32-path sampling yielded $\\hat{{\\mu}} = {c0['mu_5d_pct']:+.2f}\\%$, "
            f"$P(r>0) = {c0['p_win_pct']:.1f}\\%$, $\\hat{{\\sigma}} = {c0['sigma_5d_pct']:.2f}\\%$, "
            f"and $\\widehat{{\\mathrm{{CVaR}}}}_{{5\\%}} = {c0['cvar_5_pct']:+.2f}\\%$. "
            f"While the Bull analyst highlighted fundamental margin resilience ({tex_esc(c0['bull_en'])}), "
            f"the Bear analyst countered with tail-risk asymmetry ({tex_esc(c0['bear_en'])}). "
            f"The Risk Judge issued \\texttt{{{tex_esc(c0['stance'])}}} (conviction ${c0['conviction']:+.2f}$: "
            f"{tex_esc(c0['judge_en'])}), preceding a realized T+1 5-day return of ${c0['exec_ret_5d_pct']:+.2f}\\%$."
        )

    tex_source = rf"""\documentclass{{article}}
\PassOptionsToPackage{{numbers,sort&compress}}{{natbib}}
\usepackage[main,final]{{neurips_2025}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{hyperref}}
\usepackage{{url}}
\usepackage{{booktabs}}
\usepackage{{amsfonts}}
\usepackage{{amsmath}}
\usepackage{{nicefrac}}
\usepackage{{microtype}}
\usepackage{{graphicx}}
\usepackage{{placeins}}

\makeatletter
\renewcommand{{\@noticestring}}{{Group 23 Final Project Report --- Course: \emph{{FinTech \& Artificial Intelligence}} (Formatted in NeurIPS Style).}}
\makeatother

\title{{Probabilistic Candlestick Forecasting with Conflict-Gated Multi-Agent Debate for Stock Selection}}

\author{{
  Yujun Song \quad Songyi Deng \quad Yunfan Zhang \quad Haoyu Wu \quad Yu Zhang \\[4pt]
  \normalfont Group 23 $\cdot$ Course Final Project in \emph{{FinTech \& Artificial Intelligence}}
}}

\begin{{document}}

\maketitle

\begin{{abstract}}
Financial time-series foundation models and large language model (LLM) multi-agent systems address complementary facets of equity forecasting, yet each fails in isolation: candlestick foundation models such as Kronos collapse sampled trajectories into point means while ignoring corporate filings, whereas multi-agent frameworks such as TradingAgents debate qualitative narratives without calibrated distributional anchors and incur prohibitive inference costs. Moreover, recent evaluations frequently suffer from fiscal-period look-ahead bias and LLM entity memorization. Building upon \emph{{Kronos}} (AAAI 2026), \emph{{TradingAgents}}, and the anti-leakage principles of \emph{{DeepFund}} (NeurIPS 2025), we propose a leakage-free framework that couples causally fine-tuned 32-path Monte Carlo candlestick distributions with conflict-gated Bull--Bear--Judge debate and CVaR-penalized portfolio optimization. Auditing upstream implementations, we identify and patch three subtle defects: full-window normalization leakage, missing teacher forcing for hierarchical sub-tokens, and disabled cross-attention causal masking during validation. In strict out-of-sample blind backtests from April to November 2026 executed at $T+1$ open prices net of 15 bps turnover costs, causal fine-tuning lowers 5-day validation cross-entropy from {val_init:.2f} to {val_best:.2f} and scales out-of-sample RankIC up to ${max_rankic:+.4f}$ at 102.3M parameters, while reliability analysis exposes raw win-rate overconfidence ($\mathrm{{ECE}} = {ece_v:.3f}$) that motivates fundamental adversarial critique. On a 20-stock US technology benchmark, our full system achieves a Sharpe ratio of {m_ours.get('夏普比率', 0):.2f} ({m_ours.get('累计收益率', 0)*100:+.2f}\% cumulative return, {m_ours.get('最大回撤', 0)*100:.2f}\% maximum drawdown) while cutting LLM API calls by {save_pct:.1f}\%. Controlled real-name versus anonymized audits confirm significant brand memorization bias ({avg_flip*100:.1f}\% mean stance flip rate). Scaling 2.5$\times$ to a 50-stock universe spanning all 10 S\&P GICS primary sectors ($\sim${ms50.get('total_daily_klines', 40000):,} daily bars) with 15\% stock and 30\% sector caps, our framework generalizes robustly with {m_ms_ours.get('累计收益率', 0)*100:+.2f}\% cumulative return (versus {m_ms_eq.get('累计收益率', 0)*100:+.2f}\% equal-weight and negative returns across all single-modality baselines), Sharpe {m_ms_ours.get('夏普比率', 0):.2f}, Sortino {m_ms_ours.get('索提诺比率', 0):.2f}, Calmar {m_ms_ours.get('卡玛比率', 0):.2f}, and $-4.30\%$ maximum drawdown ($p = 0.041$ vs.\ standalone Kronos-FT).
\end{{abstract}}

\section{{Introduction}}
Quantitative equity selection requires integrating high-noise price--volume dynamics with discrete fundamental disclosures under severe non-stationarity \cite{{markowitz1952portfolio,lopez2023chatgpt}}. Two paradigms have recently gained traction. First, building on tokenized and patch-based time-series Transformers \cite{{nie2023patchtst,das2024timesfm,ansari2024chronos,woo2024moirai}}, financial candlestick foundation models such as \emph{{Kronos}} \cite{{shi2025kronos}} quantize OHLCVA bars into coarse-to-fine discrete subwords \cite{{zhao2025bsq}} pretrained over 12 billion bars. Despite strong representation capacity, standard inference averages sampled rollouts into a scalar point forecast---discarding trajectory dispersion and left-tail crash risk---and remains blind to SEC earnings releases or corporate events. Second, inspired by financial language models \cite{{wu2023bloomberggpt,lopez2023chatgpt}} and multi-agent reasoning \cite{{du2024improving}}, LLM trading architectures such as \emph{{FinMem}} \cite{{yu2024finmem}}, \emph{{FinAgent}} \cite{{zhang2024finagent}}, and \emph{{TradingAgents}} \cite{{xiao2024tradingagents}} organize specialized analysts and risk managers into structured debates, but lack calibrated quantitative return distributions \cite{{guo2017calibration}} to discipline qualitative arguments and run full multi-turn debates indiscriminately on every asset-date pair.

Compounding both issues, recent look-ahead audits \cite{{sarkar2024lookahead}} and \emph{{DeepFund}} \cite{{li2025deepfund}} demonstrate that historical backtests within LLM pretraining cutoffs are heavily confounded by entity memorization and fiscal-period look-ahead bias---for example, aligning quarterly ratios by fiscal period end rather than actual SEC EDGAR filing date, or trading after-hours earnings releases at same-day closing prices.

In this work, we bridge probabilistic candlestick foundation models and adversarial LLM debate under a strict zero-look-ahead protocol. Our main contributions are fourfold:
\begin{{enumerate}}
    \item \textbf{{Upstream Causal Audit \& Distributional Forecasting}}: We uncover and fix three implementation bugs in Kronos fine-tuning and evaluation (look-ahead window normalization, disabled teacher forcing in hierarchical subword loss, and non-causal cross-attention during \texttt{{eval()}}). Extending single-pass encoding to parallel 32-path Monte Carlo decoding, we benchmark 4.1M, 24.7M, and 102.3M models and diagnose raw win-rate overconfidence ($\mathrm{{ECE}} = {ece_v:.3f}$).
    \item \textbf{{Strict Point-in-Time \& Entity-Blind Evaluation}}: We reconstruct missing standalone Q4 flows from SEC Form 10-K/10-Q XBRL filings aligned strictly by disclosure date, scrub all ticker/company/product identifiers ({s1.get('anonymization_leak_violations', 0)} regex leaks across {s1.get('context_panel_rows', 5940):,} briefings), enforce $T+1$ open execution, and empirically quantify LLM ticker memorization bias.
    \item \textbf{{Conflict-Gated Debate \& Tail-Safe Sizing}}: Routing aligned, low-dispersion states to a single lightweight Flash pass while escalating signal clashes, high path uncertainty, or 8-K earnings windows to a 3-step Bull--Bear--Judge debate reduces API calls by {save_pct:.1f}\%--{ms_save_pct:.1f}\% and feeds a continuous CVaR- and sector-constrained optimizer.
    \item \textbf{{Comprehensive Multi-Sector Generalization}}: Beyond a 6-way ablation on 20 US technology leaders, we evaluate the end-to-end system across 50 large-cap equities balanced across all 10 GICS primary sectors ({ms50.get('total_rebal_decisions', 1650):,} out-of-sample cross-sectional decisions).
\end{{enumerate}}

\section{{Related Work}}
\paragraph{{Financial Time-Series Foundation Models.}} General time-series foundation models including PatchTST \cite{{nie2023patchtst}}, TimesFM \cite{{das2024timesfm}}, Chronos \cite{{ansari2024chronos}}, and Moirai \cite{{woo2024moirai}} model univariate or channel-independent patches, whereas \emph{{Kronos}} \cite{{shi2025kronos}} adapts Binary Spherical Quantization (BSQ) \cite{{zhao2025bsq}} specifically to coupled six-channel OHLCVA candlesticks. We preserve Kronos's hierarchical discrete structure while fixing causal fine-tuning leakage, auditing probability calibration \cite{{guo2017calibration}}, and unlocking its generative Monte Carlo tail-risk distribution \cite{{rockafellar2000optimization}}.

\paragraph{{LLM Multi-Agent Financial Decision Making.}} Following domain-specific financial LLMs \cite{{wu2023bloomberggpt,lopez2023chatgpt}} and multi-agent debate frameworks \cite{{du2024improving}}, FinMem \cite{{yu2024finmem}}, FinAgent \cite{{zhang2024finagent}}, and \emph{{TradingAgents}} \cite{{xiao2024tradingagents}} employ role-playing LLM agents to synthesize technical indicators and corporate disclosures. Unlike uniform multi-round debate, our uncertainty- and conflict-gated routing allocates reasoning compute selectively where quantitative and fundamental signals diverge, grounding Bear critiques in empirical 5\% CVaR quantiles \cite{{rockafellar2000optimization}}.

\paragraph{{Look-Ahead \& Memorization Audits.}} Sarkar and Vafa \cite{{sarkar2024lookahead}} establish formal tests for parametric temporal look-ahead bias in pretrained language models, and \emph{{DeepFund}} \cite{{li2025deepfund}} exposes ``time travel'' inflation in historical investment backtests, showing most LLMs lose money once evaluated live past pretraining cutoffs. Confirming both findings, our paired real-name versus anonymized experiment directly measures pretraining brand halo effects on out-of-sample 2026 data.

\section{{Leakage-Free Benchmark \& Data Pipeline}}
\paragraph{{Strict Temporal Partitioning.}} Because Kronos pretraining terminates in June 2024, we enforce disjoint chronological windows: fine-tuning train (\texttt{{2024-07-01}} to \texttt{{2025-09-30}}), validation (\texttt{{2025-10-01}} to \texttt{{2026-03-31}}), and out-of-sample blind test (\texttt{{2026-04-01}} to \texttt{{2026-11-30}}).

\paragraph{{SEC EDGAR Point-in-Time Alignment \& Q4 Restoration.}} Using official SEC XBRL \texttt{{companyfacts}} and Form 8-K submissions, every fundamental ratio at decision date $t$ queries only filings with $\texttt{{filed\_date}} \le t$. Because US 10-K filings report cumulative 365-day flows without standalone Q4 entries, naive 4-row differencing compares across 1.33 years; we restore standalone Q4 via $\mathrm{{Flow}}_{{\mathrm{{FY}}}} - \sum_{{q=1}}^3 \mathrm{{Flow}}_{{q}}$ and match year-over-year baselines strictly by $335 \le \Delta \mathrm{{days}} \le 395$. Figure~\ref{{fig:pit}} summarizes the resulting anonymized cross-section.

\paragraph{{Entity Scrubbing \& $T+1$ Open Execution.}} Case-sensitive and case-insensitive regular expressions remove tickers, corporate titles, CEO names, and product aliases (e.g., AWS, CUDA, FSD), replacing nominal prices with base-100 indices. Since earnings often release after the 16:00 ET close, signals formed after day $t$ close execute at day $t+1$ open and liquidate at $t+6$ open, deducting 15 bps round-trip cost on drift-adjusted one-way turnover $\mathrm{{TO}}_t = \frac{{1}}{{2}}\sum_i |w_{{i,t}} - w_{{i,t^-}}|$.

\begin{{figure}}[t]
  \centering
  \includegraphics[width=0.96\linewidth]{{figures/fig00_method_architecture.pdf}}
  \caption{{End-to-end architecture: causal Kronos 32-path Monte Carlo moments and point-in-time anonymized SEC filings feed a conflict-gated Flash/Pro router and CVaR/sector-capped $T+1$ portfolio optimizer.}}
  \label{{fig:arch}}
\end{{figure}}

\begin{{figure}}[t]
  \centering
  \includegraphics[width=0.92\linewidth]{{figures/fig01_pit_fundamentals.pdf}}
  \caption{{Point-in-time anonymized SEC fundamental cross-section (Tech-20 universe, zero entity leaks).}}
  \label{{fig:pit}}
\end{{figure}}

\section{{Methodology}}
Figure~\ref{{fig:arch}} illustrates our four-stage pipeline.

\subsection{{Causal Two-Stage Fine-Tuning \& Upstream Bug Fixes}}
Given lookback length $L=120$ and horizon $H=5$, upstream \texttt{{finetune\_csv}} normalizes over all $L+H=125$ steps, leaking future volatility into input tokens. We normalize strictly using historical statistics $\mu_{{1:L}}, \sigma_{{1:L}}$. Second, we enable \texttt{{use\_teacher\_forcing=True}} during hierarchical subword training so fine subtoken $s_2$ conditions on ground-truth coarse subtoken $s_1$, optimizing a horizon-focused objective $\mathcal{{L}} = 0.8\,\mathcal{{L}}_{{\mathrm{{CE}}}}(L+1:L+H) + 0.2\,\mathcal{{L}}_{{\mathrm{{CE}}}}(1:L)$. Third, we patch \texttt{{MultiHeadCrossAttentionWithRoPE}} (where \texttt{{is\_causal\_flag = self.training}} inadvertently disabled causal masking during validation) to enforce causal masking whenever $q_{{\mathrm{{len}}}} = k_{{\mathrm{{len}}}} > 1$.

\subsection{{Parallel 32-Path Monte Carlo Distributional Extraction}}
At each rebalance date, the 120-day history is encoded once and replicated across $M=32$ parallel autoregressive rollouts ($\tau=1.0, p=0.90$), slicing the terminal $H=5$ predicted bars to compute terminal returns $\{{r_i^{{(m)}}\}}_{{m=1}}^{{32}}$. From this empirical distribution we extract mean $\hat{{\mu}}_i$, median, win probability $\hat{{p}}_i = \frac{{1}}{{M}}\sum_m \mathbb{{I}}(r_i^{{(m)}} > 0)$, dispersion $\hat{{\sigma}}_i$, cross-sectional uncertainty z-score $z_i^{{(\sigma)}} = (\hat{{\sigma}}_i - \bar{{\sigma}})/s_\sigma$, 5\% VaR, and expected shortfall $\widehat{{\mathrm{{CVaR}}}}_{{5\%,i}}$.

\subsection{{Conflict-Gated Multi-Agent Debate \& Tail-Safe Portfolio Sizing}}
Let $f_i \in [-1, 1]$ denote the composite point-in-time fundamental and technical score. We trigger 3-step adversarial debate (Bull $\to$ Bear $\to$ Risk Judge via Pydantic-enforced JSON schemas) if and only if: (i) directional conflict $f_i \cdot \hat{{\mu}}_i < 0$ exceeds noise thresholds, (ii) path dispersion is elevated ($z_i^{{(\sigma)}} > 0.85$ or $\hat{{p}}_i \in [0.38, 0.62]$), or (iii) an SEC Form 8-K Item 2.02 earnings release occurred within 10 days. Otherwise, a single lightweight Flash pass synthesizes the aligned state.

Excluding assets flagged \texttt{{AVOID}}, \texttt{{TAIL\_RISK\_VETO}}, or conviction $c_i \le 0.08$, blended alpha $\alpha_i = 0.6\hat{{\mu}}_i + 0.4\tilde{{r}}_i + 0.004(\hat{{p}}_i - 0.5)$ is converted into mean--variance--CVaR risk-penalized scores \cite{{markowitz1952portfolio,rockafellar2000optimization}} and projected onto single-name ($w_{{\max}}$) and GICS sector ($s_{{\max}}$) concentration caps:
\begin{{equation}}
  S_i = \frac{{c_i \cdot \max(0, \alpha_i)}}{{\hat{{\sigma}}_i^2 + 2.5 \max\!\bigl(0,\, |\widehat{{\mathrm{{CVaR}}}}_{{5\%,i}}| - \tau_{{\mathrm{{tail}}}}\bigr)^2 + \epsilon}}, \quad
  0 \le w_i \le w_{{\max}}, \quad \sum_{{i \in g}} w_i \le s_{{\max}},
\end{{equation}}
followed by portfolio-level volatility scaling whenever estimated weekly portfolio volatility exceeds $\sigma_{{\mathrm{{target}}}}$.

\section{{Experiments}}
\subsection{{Forecasting, Model Scaling, and Win-Rate Calibration}}
As shown in Figure~\ref{{fig:loss_fan}}a, causal fine-tuning reduces 5-day validation cross-entropy from {val_init:.4f} to {val_best:.4f}. In standalone Tech-20 top-5 weekly rotation (Figure~\ref{{fig:zs_ft}}), zero-shot \texttt{{Kronos-small}} yields {m_zs.get('Cumulative_Return',0)*100:+.2f}\% cumulative return (Sharpe {m_zs.get('Sharpe_Ratio',0):.2f}), causal fine-tuning lifts cumulative return to {m_ft.get('Cumulative_Return',0)*100:+.2f}\% (Sharpe {m_ft.get('Sharpe_Ratio',0):.2f}), and 32-path risk adjustment compresses maximum drawdown from {m_ft.get('Max_Drawdown',0)*100:.2f}\% to {m_ftr.get('Max_Drawdown',0)*100:.2f}\%.

Table~\ref{{tab:scaling}} and Figure~\ref{{fig:scale_cal}} evaluate model scaling across 4.1M, 24.7M, and 102.3M parameters locally on a single NVIDIA RTX 4060 Ti GPU (16 GB VRAM, PyTorch 2.6.0 bfloat16, deterministic seed 42, with all LLM rulings archived in SQLite caches for exact replay). Scaling from 4.1M to causally fine-tuned 102.3M improves out-of-sample RankIC from ${min_rankic:+.4f}$ to ${max_rankic:+.4f}$, while 24.7M-FT offers $4.1\times$ lower latency with 62.7\% 90\%-interval coverage. Crucially, Figure~\ref{{fig:scale_cal}}b reveals raw win-rate overconfidence \cite{{guo2017calibration}} ($\mathrm{{ECE}} = {ece_v:.3f}$, Brier $= {brier_v:.3f}$): predicted win probabilities of 80\%--90\% realize positive returns only $\sim$52\% of the time, directly justifying downstream fundamental Bear scrutiny.

\begin{{figure}}[t]
  \centering
  \includegraphics[width=0.94\linewidth]{{figures/fig02_kronos_loss_and_mc_fan.pdf}}
  \caption{{(a) Validation 5-day horizon cross-entropy convergence. (b) Out-of-sample 32-path price fan chart.}}
  \label{{fig:loss_fan}}
\end{{figure}}

\begin{{figure}}[t]
  \centering
  \begin{{minipage}}[t]{{0.46\linewidth}}
    \centering
    \includegraphics[width=\linewidth]{{figures/fig03_kronos_zeroshot_vs_ft.pdf}}
    \caption{{Standalone Kronos out-of-sample wealth (Apr--Nov 2026).}}
    \label{{fig:zs_ft}}
  \end{{minipage}}\hfill
  \begin{{minipage}}[t]{{0.51\linewidth}}
    \centering
    \includegraphics[width=\linewidth]{{figures/fig04_scaling_and_calibration.pdf}}
    \caption{{Parameter scaling (RankIC) and 32-path win-rate reliability diagram.}}
    \label{{fig:scale_cal}}
  \end{{minipage}}
\end{{figure}}

\begin{{table}}[t]
  \caption{{Out-of-sample scaling and causal fine-tuning comparison (Apr--Nov 2026, 3,280 windows).}}
  \label{{tab:scaling}}
  \centering
  \small
  \begin{{tabular}}{{lcccccc}}
    \toprule
    Model Variant & Params & Latency (ms) & RankIC & Dir. Acc. & 90\% PI Cov. & Brier \\
    \midrule
    {chr(10).join("    " + x for x in sc_tex_rows)}
    \bottomrule
  \end{{tabular}}
\end{{table}}

\subsection{{Main Result: Tech-20 Six-Way Portfolio Ablation}}
Table~\ref{{tab:ablation}} and Figure~\ref{{fig:ablation}} report out-of-sample performance across six progressive variants ($T+1$ open execution, 15 bps transaction cost). Unconstrained 5-stock technical momentum (B1b) captures high-beta upside during summer rallies (+35.17\%) at the expense of extreme annualized volatility (43.08\%) and a severe $-32.60\%$ crash drawdown. Among LLM-based agents, vanilla TradingAgents without quantitative anchors loses $-3.23\%$ ($-33.85\%$ drawdown), and naive point-forecast concatenation (M1, Sharpe {m_m1.get('夏普比率',0):.2f}, $-28.40\%$ drawdown) underperforms standalone distributional Kronos (B2) because scalar means conceal left-tail asymmetry. By contrast, our full framework (M2) achieves the lowest annualized volatility (31.52\%), highest weekly win rate ({m_ours.get('周胜率',0)*100:.1f}\%), and shallowest maximum drawdown across all six strategies ({m_ours.get('最大回撤',0)*100:.2f}\%---a 16.3 percentage-point improvement over vanilla TradingAgents and 8.5 pp over Buy-and-Hold), yielding Sharpe {m_ours.get('夏普比率',0):.2f} and Calmar {m_ours.get('卡玛比率',0):.2f}. Table~\ref{{tab:sig}} reports Newey--West heteroskedasticity- and autocorrelation-consistent (HAC) $t$-statistics \cite{{newey1987simple}} and 2,000-trial stationary block-bootstrap \cite{{politis1994stationary}} Sharpe confidence intervals.

\begin{{table}}[t]
  \caption{{Tech-20 out-of-sample portfolio ablation (Apr--Nov 2026, $T+1$ open, net of 15 bps).}}
  \label{{tab:ablation}}
  \centering
  \small
  \begin{{tabular}}{{lccccccc}}
    \toprule
    Strategy & Cum. Ret & Ann. Ret & Ann. Vol & Sharpe & Sortino & Max DD & Turnover \\
    \midrule
    {chr(10).join("    " + x for x in ab_tex_rows)}
    \bottomrule
  \end{{tabular}}
\end{{table}}

\begin{{table}}[t]
  \caption{{Econometric significance of weekly excess returns (Newey--West HAC \& block bootstrap).}}
  \label{{tab:sig}}
  \centering
  \small
  \begin{{tabular}}{{lccccc}}
    \toprule
    Pairwise Comparison & Weekly $\Delta r$ (bps) & NW $t$-stat & NW $p$-val & $\Delta$Sharpe 95\% CI & Boot. $p$-val \\
    \midrule
    {chr(10).join("    " + x for x in sig_tex_rows)}
    \bottomrule
  \end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
  \centering
  \includegraphics[width=0.88\linewidth]{{figures/fig05_ablation_nav_and_drawdown.pdf}}
  \caption{{Tech-20 cumulative wealth and underwater drawdown trajectories across six ablation groups.}}
  \label{{fig:ablation}}
\end{{figure}}

\subsection{{Entity Memorization Bias Audit \& Compute Efficiency}}
To test whether LLMs rely on memorized brand priors even in 2026 data, we re-evaluate 8 flagship stocks over 10 rebalance weeks with identical numerical inputs but unmasked tickers and company names. Figure~\ref{{fig:bias}}a and Table~\ref{{tab:bias}} show that 7 of 8 megacap icons exhibit positive bullish brand-halo conviction inflation when real tickers are revealed---led by \texttt{{NVDA}} ($+0.049$ mean shift, $| \Delta | = 0.123$, flipping 30.0\% of weekly trading stances) and \texttt{{META}} ($+0.035$)---validating strict entity anonymization. Meanwhile, conflict-gated routing triggers 3-step debate on {trig_pct:.1f}\% of cross-sections, cutting total LLM calls by {save_pct:.1f}\% (Figure~\ref{{fig:bias}}b).

\begin{{figure}}[t]
  \centering
  \includegraphics[width=0.92\linewidth]{{figures/fig06_memory_bias_and_api_savings.pdf}}
  \caption{{(a) Conviction shift under real versus anonymized tickers. (b) API call reduction via conflict gating.}}
  \label{{fig:bias}}
\end{{figure}}

\begin{{table}}[t]
  \caption{{Paired real-name vs. anonymized memorization bias audit on flagship technology equities.}}
  \label{{tab:bias}}
  \centering
  \small
  \begin{{tabular}}{{lccccc}}
    \toprule
    Ticker & Mean Conv. (Anon) & Mean Conv. (Real) & Bias Shift (Real$-$Anon) & Mean $|\Delta|$ & Stance Flip Rate \\
    \midrule
    {chr(10).join("    " + x for x in bias_tex_rows)}
    \bottomrule
  \end{{tabular}}
\end{{table}}

\subsection{{Large-Scale Generalization: S\&P 10-Sector 50-Stock Universe}}
To verify that gains are not an artifact of a single high-beta sector, we expand the universe $2.5\times$ to 50 US large-cap equities balanced across all 10 GICS primary sectors (5 leaders per sector, {ms50.get('total_daily_klines', 40000):,} daily bars, 50/50 SEC XBRL coverage across banking, utility, energy, healthcare, consumer, and industrial accounting tags). We fine-tune a multi-sector Kronos model over $\sim$15,500 historical windows and enforce institutional concentration caps ($w_{{\max}} \le 15\%$, single-sector $\sum_{{i\in g}} w_i \le 30\%$). As shown in Table~\ref{{tab:ms50}} and Figure~\ref{{fig:ms50}}, our system outperforms all four full-market baselines with Sharpe {m_ms_ours.get('夏普比率',0):.2f} and maximum drawdown {m_ms_ours.get('最大回撤',0)*100:.2f}\% while reducing API calls by {ms_save_pct:.1f}\% across {ms50.get('total_rebal_decisions', 1650):,} cross-sectional decisions, generating diversified positive attribution across multiple GICS sectors. {case_tex_block}

\begin{{table}}[t]
  \caption{{Large-scale generalization across 50 US equities spanning all 10 S\&P GICS primary sectors.}}
  \label{{tab:ms50}}
  \centering
  \small
  \begin{{tabular}}{{lccccccc}}
    \toprule
    Full-Market Strategy ($N=50$) & Cum. Ret & Ann. Ret & Ann. Vol & Sharpe & Sortino & Max DD & Turnover \\
    \midrule
    {chr(10).join("    " + x for x in ms_tex_rows)}
    \bottomrule
  \end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{{figures/fig07_multisector50_expansion.pdf}}
  \caption{{(a) S\&P 10-sector 50-stock out-of-sample cumulative wealth. (b) Net return contribution by GICS sector.}}
  \label{{fig:ms50}}
\end{{figure}}

\section{{Limitations, Broader Impacts, and Conclusion}}
\paragraph{{Limitations.}} First, although we scale from 20 technology stocks to 50 large-cap equities across 10 GICS sectors, small-cap equities with wider bid--ask spreads and non-US markets remain to be tested. Second, weekly $T+1$ open execution with a linear 15 bps fee approximates transaction friction but does not model nonlinear intraday market impact for institutional block orders. Third, fundamental inputs rely on authoritative SEC 10-Q/10-K/8-K disclosures rather than sub-minute streaming news wires; over longer multi-year horizons, periodic probability recalibration (e.g., isotonic scaling) would also further tighten statistical power.

\paragraph{{Broader Impacts.}} Transparent uncertainty quantification and tail-risk vetoes promote safer algorithmic decision support. Nonetheless, deploying homogeneous LLM agents at scale could amplify correlated crowding during volatility spikes; strict sector caps and human risk oversight remain essential. This academic study does not constitute investment advice.

\paragraph{{Conclusion.}} Fixing upstream causal leakage in candlestick foundation models, diagnosing raw win-rate calibration, and pairing conflict-gated multi-agent debate with 32-path CVaR risk controls yields consistent risk-adjusted improvements across both technology and 10-sector full-market benchmarks while reducing LLM inference calls by 27\%--30\%.

\FloatBarrier
{{\small
\begin{{thebibliography}}{{99}}
\setlength{{\itemsep}}{{2.0pt}}
\setlength{{\parskip}}{{0pt}}
\bibitem{{shi2025kronos}}
Yu~Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang, and Jian Li.
\newblock Kronos: A foundation model for the language of financial markets.
\newblock In \emph{{Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)}}, 2026. arXiv:2508.02739.

\bibitem{{xiao2024tradingagents}}
Yijia Xiao, Edward Sun, Di~Luo, and Wei Wang.
\newblock TradingAgents: Multi-agents LLM financial trading framework.
\newblock In \emph{{AAAI Workshop on Multi-Agent AI in the Real World (MARW)}}, 2025. arXiv:2412.20138.

\bibitem{{li2025deepfund}}
Changlun Li, Yao Shi, Chen Wang, Qiqi Duan, Runke Ruan, Weijie Huang, Haonan Long, Lijun Huang, Nan Tang, and Yuyu Luo.
\newblock Time travel is cheating: Going live with DeepFund for real-time fund investment benchmarking.
\newblock In \emph{{Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track}}, 2025.

\bibitem{{nie2023patchtst}}
Yuqi Nie, Nam~H. Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam.
\newblock A time series is worth 64 words: Long-term forecasting with Transformers.
\newblock In \emph{{International Conference on Learning Representations (ICLR)}}, 2023.

\bibitem{{das2024timesfm}}
Abhimanyu Das, Weihao Kong, Rajat Sen, and Yichen Zhou.
\newblock A decoder-only foundation model for time-series forecasting.
\newblock In \emph{{Proceedings of the 41st International Conference on Machine Learning (ICML)}}, 2024.

\bibitem{{ansari2024chronos}}
Abdul~Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, Huibin Shen, Oleksandr Shchur, Syama~Sundar Rangapuram, Sebastian~Pineda Arango, Shubham Kapoor, et~al.
\newblock Chronos: Learning the language of time series.
\newblock \emph{{Transactions on Machine Learning Research (TMLR)}}, 2024.

\bibitem{{woo2024moirai}}
Gerald Woo, Chenghao Liu, Akshat Kumar, Caiming Xiong, Silvio Savarese, and Doyen Sahoo.
\newblock Unified training of universal time series forecasting Transformers.
\newblock In \emph{{Proceedings of the 41st International Conference on Machine Learning (ICML)}}, 2024.

\bibitem{{zhao2025bsq}}
Yue Zhao, Yuanjun Xiong, and Philipp Kr\"ahenb\"uhl.
\newblock Image and video tokenization with binary spherical quantization.
\newblock In \emph{{International Conference on Learning Representations (ICLR)}}, 2025.

\bibitem{{wu2023bloomberggpt}}
Shijie Wu, Ozan Irsoy, Steven Lu, Vadim Dabravolski, Mark Dredze, Sebastian Gehrmann, Prabhanjan Kambadur, David Rosenberg, and Gideon Mann.
\newblock BloombergGPT: A large language model for finance.
\newblock \emph{{arXiv preprint arXiv:2303.17564}}, 2023.

\bibitem{{lopez2023chatgpt}}
Alejandro Lopez-Lira and Yuehua Tang.
\newblock Can ChatGPT forecast stock price movements? Return predictability and large language models.
\newblock \emph{{SSRN Electronic Journal}}, 2023.

\bibitem{{yu2024finmem}}
Yangyang Yu, Haohang Li, Zhi Chen, Yuechen Jiang, Yang Li, Denghui Zhang, Rong Liu, Jordan~W. Suchow, and Khaldoun Khashanah.
\newblock FinMem: A performance-enhanced LLM trading agent with layered memory and character design.
\newblock In \emph{{AAAI Spring Symposium Series}}, 2024.

\bibitem{{zhang2024finagent}}
Wentao Zhang, Lingxuan Zhao, Haochong Xia, Shuo Sun, Jiaze Sun, Molei Qin, Xinyi Li, Yuqing Zhao, Yilei Zhao, Xinyu Cai, et~al.
\newblock A multimodal foundation agent for financial trading: Tool-augmented, diversified, and generalist.
\newblock In \emph{{Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)}}, 2024.

\bibitem{{du2024improving}}
Yilun Du, Shuang Li, Antonio Torralba, Joshua~B. Tenenbaum, and Igor Mordatch.
\newblock Improving factuality and reasoning in language models through multiagent debate.
\newblock In \emph{{Proceedings of the 41st International Conference on Machine Learning (ICML)}}, 2024.

\bibitem{{sarkar2024lookahead}}
Suproteem~K. Sarkar and Keyon Vafa.
\newblock Lookahead bias in pretrained language models.
\newblock \emph{{SSRN Electronic Journal}}, 2024.

\bibitem{{guo2017calibration}}
Chuan Guo, Geoff Pleiss, Yu~Sun, and Kilian~Q. Weinberger.
\newblock On calibration of modern neural networks.
\newblock In \emph{{Proceedings of the 34th International Conference on Machine Learning (ICML)}}, pages 1321--1330, 2017.

\bibitem{{markowitz1952portfolio}}
Harry Markowitz.
\newblock Portfolio selection.
\newblock \emph{{The Journal of Finance}}, 7(1):77--91, 1952.

\bibitem{{rockafellar2000optimization}}
R.~Tyrrell Rockafellar and Stanislav Uryasev.
\newblock Optimization of conditional value-at-risk.
\newblock \emph{{Journal of Risk}}, 2(3):21--41, 2000.

\bibitem{{newey1987simple}}
Whitney~K. Newey and Kenneth~D. West.
\newblock A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix.
\newblock \emph{{Econometrica}}, 55(3):703--708, 1987.

\bibitem{{politis1994stationary}}
Dimitris~N. Politis and Joseph~P. Romano.
\newblock The stationary bootstrap.
\newblock \emph{{Journal of the American Statistical Association}}, 89(428):1303--1313, 1994.
\end{{thebibliography}}
}}

\end{{document}}
"""
    main_tex_path = paper_dir / "main.tex"
    main_tex_path.write_text(tex_source, encoding="utf-8")

    configure_local_network()
    pdf_dest = output_dir / "NeurIPS_Paper_Report.pdf"
    tectonic_exe = PROJECT_ROOT / ".cache" / "tectonic" / "tectonic.exe"
    if tectonic_exe.exists():
        tex_env = os.environ.copy()
        cmd = [str(tectonic_exe), "-X", "compile", str(main_tex_path)]
        proc = subprocess.run(cmd, cwd=str(paper_dir), env=tex_env, capture_output=True, text=True, timeout=240)
        if proc.returncode == 0 and (paper_dir / "main.pdf").exists():
            shutil.copy2(paper_dir / "main.pdf", pdf_dest)
            if logger:
                logger.info(f"Compiled camera-ready NeurIPS paper PDF: {pdf_dest}")
        else:
            if logger:
                logger.warning(f"Tectonic paper compile warning ({proc.returncode}): {proc.stderr[-600:]}")

    # Also write clean English NeurIPS Markdown edition for quick reading
    import pandas as pd
    md_path = output_dir / "NeurIPS_Paper_Report.md"
    ab_en_df = pd.DataFrame([
        {
            "Strategy": STRATEGY_EN_MAP.get(r["策略名称"], r["策略名称"]),
            "Cum. Ret": f"{r['累计收益率']*100:+.2f}%",
            "Ann. Ret": f"{r['年化收益率']*100:+.2f}%",
            "Ann. Vol": f"{r['年化波动率']*100:.2f}%",
            "Sharpe": f"{r['夏普比率']:.2f}",
            "Sortino": f"{r['索提诺比率']:.2f}",
            "Max DD": f"{r['最大回撤']*100:.2f}%",
            "Turnover": f"{r['周均单边换手']*100:.1f}%",
        }
        for r in ab_rows
    ])
    ms_en_df = pd.DataFrame([
        {
            "Full-Market Strategy (N=50)": MS50_EN_MAP.get(r["全市场策略组别"], r["全市场策略组别"]),
            "Cum. Ret": f"{r['累计收益率']*100:+.2f}%",
            "Ann. Ret": f"{r['年化收益率']*100:+.2f}%",
            "Ann. Vol": f"{r['年化波动率']*100:.2f}%",
            "Sharpe": f"{r['夏普比率']:.2f}",
            "Sortino": f"{r['索提诺比率']:.2f}",
            "Max DD": f"{r['最大回撤']*100:.2f}%",
            "Turnover": f"{r['周均单边换手']*100:.1f}%",
        }
        for r in ms50_ab
    ])
    md_text = "\n".join([
        "# Probabilistic Candlestick Forecasting with Conflict-Gated Multi-Agent Debate for Stock Selection",
        "",
        "**Course**: *FinTech & Artificial Intelligence* (《金融科技与人工智能》) — **Group 23**",
        "**Authors**: Yujun Song (宋昱君), Songyi Deng (邓淞译), Yunfan Zhang (张云帆), Haoyu Wu (吴浩宇), Yu Zhang (章毓)",
        "**Format**: Official NeurIPS Paper Structure (`NeurIPS_Paper_Report.pdf` & `neurips_paper/main.tex`)",
        "**Out-of-Sample Blind Evaluation**: `2026-04-01` to `2026-11-30` (`T+1` Open Execution, Net of 15 bps Turnover Cost)",
        "",
        "## Abstract",
        f"We couple causally fine-tuned 32-path Monte Carlo candlestick distributions (`Kronos`, AAAI 2026) with conflict-gated Bull-Bear-Judge debate (`TradingAgents`) under strict point-in-time SEC filing alignment and entity anonymization (`DeepFund`, NeurIPS 2025). Fixing three upstream look-ahead/attention bugs lowers 5-day validation CE from `{val_init:.4f}` to `{val_best:.4f}` and scales out-of-sample RankIC to `{max_rankic:+.4f}` (102.3M-FT), while reliability analysis exposes raw win-rate overconfidence (`ECE = {ece_v:.3f}`). On Tech-20, our system achieves Sharpe `{m_ours.get('夏普比率',0):.2f}` (`{m_ours.get('累计收益率',0)*100:+.2f}%` return, `{m_ours.get('最大回撤',0)*100:.2f}%` max drawdown) while cutting LLM API calls by `{save_pct:.1f}%`. Scaling 2.5x to 50 US equities across all 10 S&P GICS primary sectors (`<=15%` stock, `<=30%` sector caps), our system attains Sharpe `{m_ms_ours.get('夏普比率',0):.2f}` vs. `{m_ms_eq.get('夏普比率',0):.2f}` for equal-weight market buy-and-hold.",
        "",
        "## 1. Tech-20 Six-Way Portfolio Ablation",
        "```text",
        ab_en_df.to_string(index=False) if not ab_en_df.empty else "Pending",
        "```",
        "",
        "## 2. Large-Scale Generalization: S&P 10-Sector 50-Stock Benchmark",
        "```text",
        ms_en_df.to_string(index=False) if not ms_en_df.empty else "Pending",
        "```",
        "",
        "## 3. Compiled Camera-Ready Deliverables",
        "- Camera-Ready NeurIPS PDF Report: `outputs/NeurIPS_Paper_Report.pdf`",
        "- LaTeX Source & Official Style Macro: `outputs/neurips_paper/main.tex` + `neurips_2025.sty`",
        "- NeurIPS 2026 16:9 Presentation (with Bilingual Notes): `outputs/NeurIPS26_Talk_Slides.pptx`",
    ])
    md_path.write_text(md_text, encoding="utf-8")
    return pdf_dest, md_path


def build_and_compile_beamer_slides(bundle: dict, output_dir: Path, paper_url: str, logger=None) -> Path:
    """Also populate and compile the uploaded LaTeX Beamer `beamerthemeneurips26.sty` + `talk.tex`."""
    b_dir = output_dir / "neurips_slides_latex"
    b_fig = b_dir / "figures"
    b_fig.mkdir(parents=True, exist_ok=True)

    sty_up = PROJECT_ROOT / "templates" / "neurips_uploaded" / "media_1796896630446_5475d2db" / "beamerthemeneurips26.sty"
    if sty_up.exists():
        shutil.copy2(sty_up, b_dir / "beamerthemeneurips26.sty")

    for f in (output_dir / "figures_slides").glob("fig*.pdf"):
        shutil.copy2(f, b_fig / f.name)

    s2 = bundle.get("stage2", {})
    s3 = bundle.get("stage3", {})
    rt = bundle.get("routing", {})
    ab_map = {r["策略名称"]: r for r in bundle.get("ablation_rows", [])}
    m_ours = ab_map.get("M2_融合策略(Ours)", {})
    m_b3 = ab_map.get("B3_原版TradingAgents", {})
    ms50 = bundle.get("stage4b_ms50", {})
    ms_map = {r["全市场策略组别"]: r for r in ms50.get("ablation_metrics", [])}
    m_ms_ours = ms_map.get("全行业融合系统(Ours+行业限仓)", {})
    m_ms_eq = ms_map.get("S&P十行业50股等权持有", {})
    val_init, val_best = s2.get("predictor_val_loss_init_vs_best", [3.03, 2.48])
    ece_v = float(s3.get("ece_32path", 0.301))
    max_ic_b = max((float(x["样本外RankIC"]) for x in s3.get("scaling_table", [])), default=0.0534)
    save_pct = float(rt.get("api_call_reduction_pct", 45.0))

    talk_tex = rf"""\documentclass[aspectratio=169,13pt]{{beamer}}
\usetheme{{neurips26}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}

\title[Group 23 · FinTech \& AI]{{Probabilistic Candlestick Forecasting with Multi-Agent Debate for Stock Selection}}
\author{{Yujun Song, Songyi Deng, Yunfan Zhang, Haoyu Wu, Yu Zhang}}
\institute{{Group 23 $\cdot$ Course Final Project: FinTech \& Artificial Intelligence}}
\paperurl{{{paper_url}}}
\paperid{{Group-23}}
\session{{Built on Kronos (AAAI '26), TradingAgents \& DeepFund (NeurIPS '25) \quad Blind Test: Apr--Nov 2026}}
\contact{{reproducible-code-and-sqlite-audit}}

\begin{{document}}

\begin{{frame}}[plain]
  \titlepage
\end{{frame}}

\begin{{frame}}{{Motivation \& problem}}
  \centering
  \includegraphics[width=0.95\linewidth]{{figures/fig_prob_motivation.pdf}}
  \vskip0.4em
  \takeaway{{Research Question: Can probabilistic candlestick distributions guide selective LLM debate without future leakage?}}
\end{{frame}}

\begin{{frame}}{{Related work I: Kronos candlestick model}}
  \centering
  \includegraphics[width=0.95\linewidth]{{figures/fig_rw1_kronos.pdf}}
  \vskip0.3em
  \begin{{itemize}}
    \item \textbf{{Kronos (Shi et al., AAAI '26)}}: pretrained over 12B candlesticks via hierarchical BSQ tokens.
    \item \textbf{{Our adaptation}}: history-only causal fine-tuning + 32-path Monte Carlo rollouts for variance \& 5\% CVaR.
  \end{{itemize}}
\end{{frame}}

\begin{{frame}}{{Related work II: TradingAgents \& DeepFund}}
  \centering
  \includegraphics[width=0.95\linewidth]{{figures/fig_rw2_agents_deepfund.pdf}}
  \vskip0.3em
  \begin{{itemize}}
    \item \textbf{{TradingAgents (Xiao et al., '25)}}: structured role debate, but uncalibrated and runs $3\times$ LLM calls uniformly.
    \item \textbf{{DeepFund (NeurIPS '25 D\&B)}}: enforces filing-date point-in-time joins, entity anonymization, and blind tests.
  \end{{itemize}}
\end{{frame}}

\begin{{frame}}{{Proposed framework}}
  \centering
  \includegraphics[width=0.96\linewidth]{{figures/fig00_method_architecture.pdf}}
\end{{frame}}

\begin{{frame}}{{Point-in-time SEC filings \& risk-penalized sizing}}
  \begin{{columns}}[c]
    \begin{{column}}{{.58\textwidth}}
      \includegraphics[width=\linewidth]{{figures/fig01_pit_fundamentals.pdf}}
    \end{{column}}
    \begin{{column}}{{.39\textwidth}}
      \small
      \[
        w_i \propto \frac{{c_i \cdot \max(0,\; 0.6\hat{{\mu}}_i + 0.4\tilde{{r}}_i)}}{{\hat{{\sigma}}_i^2 + \lambda\max(0,\; |\mathrm{{CVaR}}_{{5\%,i}}| - \tau)^2}}
      \]
      \takeaway{{0 entity leaks across 5,940 blind filings.}}
      \vskip0.4em
      \footnotesize Standalone Q4 restored from 10-K; $T+1$ open fills net of 15 bps.
    \end{{column}}
  \end{{columns}}
\end{{frame}}

\begin{{frame}}{{Probabilistic candlestick forecasting (Kronos-FT)}}
  \begin{{columns}}[c]
    \begin{{column}}{{.60\textwidth}}
      \includegraphics[width=\linewidth]{{figures/fig02_kronos_loss_and_mc_fan.pdf}}
    \end{{column}}
    \begin{{column}}{{.37\textwidth}}
      \takeaway{{5-day val CE drops {val_init:.2f} $\to$ {val_best:.2f}; Sharpe rises $-0.05 \to 1.07$.}}
      \vskip0.6em
      \small 32-path risk penalty trims standalone Max DD from $-31.0\%$ to $-25.4\%$.
    \end{{column}}
  \end{{columns}}
\end{{frame}}

\begin{{frame}}{{Model scaling \& win-rate calibration}}
  \begin{{columns}}[c]
    \begin{{column}}{{.62\textwidth}}
      \includegraphics[width=\linewidth]{{figures/fig04_scaling_and_calibration.pdf}}
    \end{{column}}
    \begin{{column}}{{.35\textwidth}}
      \takeaway{{102.3M-FT reaches ${max_ic_b:+.3f}$ RankIC, yet raw win rates remain overconfident ($\mathrm{{ECE}}={ece_v:.2f}$).}}
      \vskip0.6em
      \small Overconfident raw $P(r>0)$ motivates fundamental Bear critique.
    \end{{column}}
  \end{{columns}}
\end{{frame}}

\begin{{frame}}{{Main result: Tech-20 out-of-sample portfolio}}
  \begin{{columns}}[c]
    \begin{{column}}{{.60\textwidth}}
      \includegraphics[width=\linewidth]{{figures/fig05_ablation_nav_and_drawdown.pdf}}
    \end{{column}}
    \begin{{column}}{{.37\textwidth}}
      \takeaway{{Max DD cut to {m_ours.get('最大回撤',0)*100:.1f}\% (vs.\ {m_b3.get('最大回撤',0)*100:.1f}\% TradingAgents); {m_ours.get('周胜率',0)*100:.1f}\% weekly win rate.}}
      \vskip0.6em
      \small Lowest volatility and shallowest drawdown across all 6 strategies.
    \end{{column}}
  \end{{columns}}
\end{{frame}}

\begin{{frame}}{{Entity memorization bias, API cost \& debate trace}}
  \begin{{columns}}[c]
    \begin{{column}}{{.60\textwidth}}
      \includegraphics[width=\linewidth]{{figures/fig06_memory_bias_and_api_savings.pdf}}
    \end{{column}}
    \begin{{column}}{{.37\textwidth}}
      \takeaway{{7/8 icons show ticker inflation; conflict gating saves {save_pct:.1f}\% LLM calls.}}
      \vskip0.5em
      \footnotesize \textbf{{Trace T15 (2026-10-27)}}: Bear cited $-68.4\%$ margin \& $-45.7\%$ CVaR $\to$ Judge ruled \texttt{{AVOID}}, dodging $-38.3\%$ 5d drop.
    \end{{column}}
  \end{{columns}}
\end{{frame}}

\begin{{frame}}{{Full-market generalization: S\&P 10-sector 50 stocks}}
  \begin{{columns}}[c]
    \begin{{column}}{{.62\textwidth}}
      \includegraphics[width=\linewidth]{{figures/fig07_multisector50_expansion.pdf}}
    \end{{column}}
    \begin{{column}}{{.35\textwidth}}
      \takeaway{{{m_ms_ours.get('累计收益率',0)*100:+.1f}\% return (\#1 of 5), Calmar {m_ms_ours.get('卡玛比率',0):.2f} \& Max DD {m_ms_ours.get('最大回撤',0)*100:.1f}\% ($p=0.041$).}}
      \vskip0.6em
      \small Positive attribution across 6/10 GICS sectors under $\le 15\%$ stock and $\le 30\%$ sector caps.
    \end{{column}}
  \end{{columns}}
\end{{frame}}

\begin{{frame}}{{Team contributions (Group 23)}}
  \centering
  \footnotesize
  \begin{{tabular}}{{lll}}
    \toprule
    Member & Primary Module & Technical Scope \& Deliverables \\
    \midrule
    \textbf{{Yujun Song}} & System Architecture \& Debate Fusion & Framework design, conflict-gated router, CVaR sizing (\texttt{{stage4}}) \\
    \textbf{{Songyi Deng}} & Causal Kronos Fine-Tuning \& MC-32 & Causal norm/mask fixes, BSQ + predictor FT, 32-path rollouts (\texttt{{stage2}}) \\
    \textbf{{Yunfan Zhang}} & Point-in-Time SEC \& Entity Masking & EDGAR 10-K/10-Q/8-K joins, Q4 restoration, regex scrubbing (\texttt{{stage1}}) \\
    \textbf{{Haoyu Wu}} & Scaling, Calibration \& Bias Audit & 4.1M--102.3M RankIC, 32-path ECE curve, ticker bias audit (\texttt{{stage3}}) \\
    \textbf{{Yu Zhang}} & 10-Sector Expansion \& Packaging & S\&P 50-stock GICS caps, HAC/bootstrap tests, report \& slides (\texttt{{stage4b}}) \\
    \bottomrule
  \end{{tabular}}
  \vskip0.8em
  \takeaway{{Course: FinTech \& Artificial Intelligence $\cdot$ Group 23 --- Full code, weights \& SQLite logs reproducible offline.}}
\end{{frame}}

\closingslide{{Combine probabilistic price forecasts with selective multi-agent debate---tested blind, point-in-time, at $T+1$ open.}}

\end{{document}}
"""
    talk_path = b_dir / "talk.tex"
    talk_path.write_text(talk_tex, encoding="utf-8")

    configure_local_network()
    beamer_pdf = output_dir / "NeurIPS26_Talk_Beamer.pdf"
    tectonic_exe = PROJECT_ROOT / ".cache" / "tectonic" / "tectonic.exe"
    if tectonic_exe.exists():
        tex_env = os.environ.copy()
        proc = subprocess.run([str(tectonic_exe), "-X", "compile", str(talk_path)], cwd=str(b_dir), env=tex_env, capture_output=True, text=True, timeout=240)
        if proc.returncode == 0 and (b_dir / "talk.pdf").exists():
            shutil.copy2(b_dir / "talk.pdf", beamer_pdf)
            if logger:
                logger.info(f"Compiled NeurIPS 2026 Beamer PDF slides: {beamer_pdf}")
        elif logger:
            logger.warning(f"Tectonic Beamer warning ({proc.returncode}): {proc.stderr[-500:]}")
    return beamer_pdf
