# Probabilistic Candlestick Forecasting with Conflict-Gated Multi-Agent Debate for Stock Selection

**Course**: *FinTech & Artificial Intelligence* (《金融科技与人工智能》) — **Group 23**
**Authors**: Yujun Song (宋昱君), Songyi Deng (邓淞译), Yunfan Zhang (张云帆), Haoyu Wu (吴浩宇), Yu Zhang (章毓)
**Format**: Official NeurIPS Paper Structure (`NeurIPS_Paper_Report.pdf` & `neurips_paper/main.tex`)
**Out-of-Sample Blind Evaluation**: `2026-04-01` to `2026-11-30` (`T+1` Open Execution, Net of 15 bps Turnover Cost)

## Abstract
We couple causally fine-tuned 32-path Monte Carlo candlestick distributions (`Kronos`, AAAI 2026) with conflict-gated Bull-Bear-Judge debate (`TradingAgents`) under strict point-in-time SEC filing alignment and entity anonymization (`DeepFund`, NeurIPS 2025). Fixing three upstream look-ahead/attention bugs lowers 5-day validation CE from `3.0255` to `2.4807` and scales out-of-sample RankIC to `+0.0535` (102.3M-FT), while reliability analysis exposes raw win-rate overconfidence (`ECE = 0.301`). On Tech-20, our system achieves Sharpe `0.77` (`+15.34%` return, `-17.56%` max drawdown) while cutting LLM API calls by `29.7%`. Scaling 2.5x to 50 US equities across all 10 S&P GICS primary sectors (`<=15%` stock, `<=30%` sector caps), our system attains Sharpe `0.94` vs. `0.94` for equal-weight market buy-and-hold.

## 1. Tech-20 Six-Way Portfolio Ablation
```text
                           Strategy Cum. Ret Ann. Ret Ann. Vol Sharpe Sortino  Max DD Turnover
     B1a: Equal-Weight (Buy & Hold)  +15.63%  +24.83%   34.94%   0.71    1.19 -26.10%     1.5%
       B1b: Momentum (RSI/MACD/20d)  +35.17%  +58.45%   43.08%   1.36    3.23 -32.60%    34.6%
         B2: Kronos-FT + MC-32 Only  +20.16%  +32.38%   37.30%   0.87    1.50 -25.43%    59.8%
          B3: Vanilla TradingAgents   -3.23%   -4.89%   39.08%  -0.13   -0.21 -33.85%    60.1%
    M1: Naive Point-Forecast Concat  +14.43%  +22.86%   37.79%   0.60    1.08 -28.40%    53.1%
M2: Calibrated Debate + CVaR (Ours)  +15.34%  +24.36%   31.52%   0.77    1.39 -17.56%    55.4%
```

## 2. Large-Scale Generalization: S&P 10-Sector 50-Stock Benchmark
```text
           Full-Market Strategy (N=50) Cum. Ret Ann. Ret Ann. Vol Sharpe Sortino  Max DD Turnover
  Equal-Weight (50 Stocks, 10 Sectors)   +4.76%   +7.35%    7.83%   0.94    1.61  -4.53%     1.5%
        Cross-Sector Momentum (Top-10)   -6.29%   -9.44%   12.73%  -0.74   -1.13 -13.23%    42.6%
       Multi-Sector Kronos-FT (Top-10)   -4.25%   -6.41%   12.18%  -0.53   -1.26 -11.52%    60.3%
            Multi-Sector TradingAgents   -3.34%   -5.05%   10.56%  -0.48   -0.80 -11.40%    60.1%
Ours (Gated Debate + Sector/CVaR Caps)   +6.43%   +9.98%   10.62%   0.94    2.01  -4.30%    55.7%
```

## 3. Compiled Camera-Ready Deliverables
- Camera-Ready NeurIPS PDF Report: `outputs/NeurIPS_Paper_Report.pdf`
- LaTeX Source & Official Style Macro: `outputs/neurips_paper/main.tex` + `neurips_2025.sty`
- NeurIPS 2026 16:9 Presentation (with Bilingual Notes): `outputs/NeurIPS26_Talk_Slides.pptx`