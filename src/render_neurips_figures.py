# -*- coding: utf-8 -*-
"""
NeurIPS-Style Publication Figure Renderer (All-English, Minimal Text, Vector PDF + 300-DPI PNG).
Produces two synchronized background variants:
  1. outputs/figures/        -> Pure white (#FFFFFF) for NeurIPS LaTeX paper & dashboard
  2. outputs/figures_slides/ -> NeurIPS 2026 talk cream (#FBF9F4) for seamless slide embedding
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import (
    VENDOR_KRONOS_DIR, DATA_RAW_DIR, DATA_ANON_DIR, CKPT_DIR, OUTPUT_DIR, FIG_DIR,
    fetch_hf_mirror_repo,
)

FIG_SLIDES_DIR = OUTPUT_DIR / "figures_slides"
FIG_DIR.mkdir(parents=True, exist_ok=True)
FIG_SLIDES_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito + NeurIPS 2026 Ink/Accent Palette
C_INK = "#14242B"
C_PAPER = "#FBF9F4"
C_SOFT = "#F1ECDF"
C_GOLD = "#E0A100"
C_MUTED = "#5B676D"
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"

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


def _setup_mpl(bg_color: str = "#FFFFFF"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": bg_color,
        "figure.facecolor": bg_color,
        "savefig.facecolor": bg_color,
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.dpi": 300,
    })
    return plt


def _save_dual(fig_fn, stem: str):
    """Render each figure on both #FFFFFF (paper) and #FBF9F4 (NeurIPS 2026 cream slides)."""
    for bg, out_dir in [("#FFFFFF", FIG_DIR), (C_PAPER, FIG_SLIDES_DIR)]:
        plt = _setup_mpl(bg)
        fig = fig_fn(plt, bg)
        if fig is not None:
            fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor=bg)
            fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor=bg)
            plt.close(fig)


def _draw_mini_candlesticks(ax, x0, y0, w, h):
    """Draws a crisp mini candlestick + volume chart inside an axis rectangle."""
    import numpy as np
    from matplotlib.patches import Rectangle
    opens =  [0.32, 0.40, 0.36, 0.48, 0.56, 0.50, 0.62, 0.58, 0.70]
    closes = [0.42, 0.35, 0.50, 0.57, 0.49, 0.63, 0.57, 0.72, 0.80]
    highs =  [0.47, 0.45, 0.55, 0.62, 0.61, 0.68, 0.67, 0.77, 0.86]
    lows =   [0.27, 0.30, 0.32, 0.43, 0.44, 0.46, 0.51, 0.53, 0.65]
    vols =   [0.45, 0.35, 0.65, 0.55, 0.50, 0.75, 0.48, 0.82, 0.90]
    n = len(opens)
    dx = w / (n + 0.6)
    bw = dx * 0.56
    y_vol_h = h * 0.22
    y_px_0 = y0 + y_vol_h + h * 0.06
    y_px_h = h * 0.70
    ax.plot([x0, x0 + w], [y_px_0 - h * 0.03, y_px_0 - h * 0.03], color="#CBD5E1", lw=0.6)
    for i in range(n):
        cx = x0 + (i + 0.8) * dx
        up = closes[i] >= opens[i]
        col = C_GREEN if up else C_VERM
        ax.plot([cx, cx], [y_px_0 + lows[i] * y_px_h, y_px_0 + highs[i] * y_px_h], color=col, lw=0.9)
        yb = y_px_0 + min(opens[i], closes[i]) * y_px_h
        yh = max(abs(closes[i] - opens[i]) * y_px_h, 0.025)
        ax.add_patch(Rectangle((cx - bw / 2, yb), bw, yh, facecolor=col if up else col, edgecolor=col, lw=0.6, alpha=0.88))
        ax.add_patch(Rectangle((cx - bw / 2, y0), bw, vols[i] * y_vol_h, facecolor="#94A3B8", edgecolor="none", alpha=0.65))


def _draw_mini_fan_and_tail(ax, x0, y0, w, h):
    """Draws a mini 32-path Monte Carlo fan + right-side return density with shaded 5% CVaR tail."""
    import numpy as np
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 6)
    w_fan = w * 0.68
    paths = []
    for k in range(18):
        drift = rng.normal(0.06, 0.22)
        noise = rng.normal(0, 0.08, size=6)
        noise[0] = 0.0
        p = 0.52 + drift * t + np.cumsum(noise) * 0.32
        p = np.clip(p, 0.06, 0.94)
        paths.append(p)
        ax.plot(x0 + t * w_fan, y0 + p * h, color=C_SKY, lw=0.65, alpha=0.38)
    arr = np.array(paths)
    q10, q50, q90 = np.percentile(arr, [10, 50, 90], axis=0)
    ax.fill_between(x0 + t * w_fan, y0 + q10 * h, y0 + q90 * h, color=C_BLUE, alpha=0.16)
    ax.plot(x0 + t * w_fan, y0 + q50 * h, color=C_BLUE, lw=1.6)
    # Right-side rotated Gaussian-skewed density + shaded left tail
    yd = np.linspace(0.04, 0.96, 80)
    dens = np.exp(-((yd - 0.56) ** 2) / (2 * 0.17 ** 2)) + 0.28 * np.exp(-((yd - 0.20) ** 2) / (2 * 0.08 ** 2))
    dens = dens / dens.max() * (w * 0.26)
    xd_base = x0 + w_fan + w * 0.04
    ax.plot([xd_base, xd_base], [y0 + 0.03 * h, y0 + 0.97 * h], color="#64748B", lw=0.75)
    ax.plot(xd_base + dens, y0 + yd * h, color=C_INK, lw=1.0)
    mask = yd <= 0.26
    ax.fill_betweenx(y0 + yd[mask] * h, xd_base, xd_base + dens[mask], color=C_VERM, alpha=0.55)
    ax.text(xd_base + w * 0.20, y0 + 0.22 * h, "5% tail", fontsize=7.0, fontweight="bold", color=C_VERM, ha="left", va="center")


def render_fig_prob_motivation():
    """Slide 2 visual schematic: why point-only candlestick models and unanchored LLM debates fail."""
    import numpy as np
    from matplotlib.patches import FancyBboxPatch, Circle

    def _draw(plt, bg):
        plt.rcParams["mathtext.fontset"] = "cm"
        fig, ax = plt.subplots(figsize=(11.4, 3.25), dpi=300)
        ax.set_xlim(0, 11.4)
        ax.set_ylim(0, 3.25)
        ax.axis("off")

        panel_fill = "#FFFFFF" if bg == C_PAPER else "#F8FAFC"
        for px, title in [(0.10, "(a) Candlestick Foundation Model Alone (Kronos)"),
                          (5.85, "(b) Multi-Agent LLM Debate Alone (TradingAgents)")]:
            ax.add_patch(FancyBboxPatch((px, 0.12), 5.42, 2.98, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        facecolor=panel_fill, edgecolor="#94A3B8", lw=0.9, linestyle="--"))
            ax.text(px + 0.16, 2.86, title, fontsize=10.2, fontweight="bold", color=C_INK, va="center")

        # Left panel: candlesticks -> Kronos -> collapsed mean (hiding crash tail & blind to filings)
        _draw_mini_candlesticks(ax, 0.30, 0.95, 1.35, 1.55)
        ax.text(0.97, 0.72, "OHLCV Only", fontsize=8.5, color=C_MUTED, ha="center")

        ax.annotate("", xy=(2.05, 1.72), xytext=(1.72, 1.72),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.22", lw=1.1, color=C_INK))
        ax.add_patch(FancyBboxPatch((2.08, 1.22), 1.22, 1.00, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#EEF4FA", edgecolor=C_BLUE, lw=1.0))
        ax.text(2.69, 1.82, "Kronos", fontsize=9.5, fontweight="bold", color=C_INK, ha="center")
        ax.text(2.69, 1.48, "Pretrained AR", fontsize=8.0, color=C_MUTED, ha="center")

        ax.annotate("", xy=(3.72, 1.72), xytext=(3.35, 1.72),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.22", lw=1.1, color=C_INK))
        # Diverging paths collapsed to one dot
        t = np.linspace(0, 1, 6)
        for slope, al in [(0.45, 0.25), (0.18, 0.25), (-0.15, 0.25), (-0.55, 0.40)]:
            col_p = C_VERM if slope < -0.4 else "#94A3B8"
            ax.plot(3.78 + t * 1.35, 1.72 + slope * t * 0.95, color=col_p, ls=":", lw=1.0, alpha=al + 0.3)
        ax.plot(3.78 + t * 1.35, 1.72 + 0.08 * t, color=C_BLUE, lw=2.0)
        ax.scatter([5.13], [1.80], color=C_BLUE, s=36, zorder=5)
        ax.text(4.85, 2.04, r"Point mean $\bar{y}$", fontsize=8.8, fontweight="bold", color=C_BLUE, ha="center")
        ax.text(4.55, 0.98, "Crash tail discarded", fontsize=8.2, color=C_VERM, fontweight="bold", ha="center")
        ax.text(2.80, 0.36, "× Blind to SEC 10-Q / 8-K filings    × Collapses tail risk",
                fontsize=8.8, color=C_VERM, fontweight="bold", ha="center")

        # Right panel: Filings/Indicators -> 3x LLM Debate on ALL stocks without calibrated distribution
        for iy, lbl in [(2.22, "RSI / MACD"), (1.62, "News Text"), (1.02, "Raw Ratios")]:
            ax.add_patch(FancyBboxPatch((6.05, iy - 0.20), 1.18, 0.40, boxstyle="round,pad=0.02,rounding_size=0.04",
                                        facecolor=C_SOFT, edgecolor="#94A3B8", lw=0.8))
            ax.text(6.64, iy, lbl, fontsize=8.2, color=C_INK, ha="center", va="center")
            ax.annotate("", xy=(7.65, 1.65), xytext=(7.26, iy),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.85, color="#64748B"))

        # 3-agent debate ring
        nodes = [(8.15, 2.20, "Bull", C_GREEN), (8.15, 1.08, "Bear", C_VERM), (9.22, 1.64, "Judge", C_BLUE)]
        for nx, ny, nlbl, ncol in nodes:
            ax.add_patch(Circle((nx, ny), 0.34, facecolor="#FFFFFF", edgecolor=ncol, lw=1.3))
            ax.text(nx, ny, nlbl, fontsize=8.4, fontweight="bold", color=C_INK, ha="center", va="center")
        ax.annotate("", xy=(8.15, 1.46), xytext=(8.15, 1.82),
                    arrowprops=dict(arrowstyle="<->", lw=1.0, color=C_INK))
        ax.annotate("", xy=(8.86, 1.75), xytext=(8.48, 2.08),
                    arrowprops=dict(arrowstyle="-|>", lw=0.95, color=C_INK))
        ax.annotate("", xy=(8.86, 1.52), xytext=(8.48, 1.20),
                    arrowprops=dict(arrowstyle="-|>", lw=0.95, color=C_INK))

        ax.add_patch(FancyBboxPatch((9.82, 1.24), 1.28, 0.82, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#FFF7ED", edgecolor=C_VERM, lw=1.0))
        ax.text(10.46, 1.78, "3× API Cost", fontsize=8.8, fontweight="bold", color=C_VERM, ha="center")
        ax.text(10.46, 1.46, "on EVERY stock", fontsize=8.0, color=C_MUTED, ha="center")
        ax.text(8.56, 0.36, "× No calibrated return distribution    × Ticker memorization bias",
                fontsize=8.8, color=C_VERM, fontweight="bold", ha="center")
        return fig

    _save_dual(_draw, "fig_prob_motivation")


def render_fig_rw1_kronos():
    """Slide 3 Related Work I schematic: Kronos (AAAI 2026) BSQ hierarchical tokenization & gap."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    def _draw(plt, bg):
        plt.rcParams["mathtext.fontset"] = "cm"
        fig, ax = plt.subplots(figsize=(11.4, 3.45), dpi=300)
        ax.set_xlim(0, 11.4)
        ax.set_ylim(0, 3.45)
        ax.axis("off")

        pfill = "#FFFFFF" if bg == C_PAPER else "#F8FAFC"
        # Stage 1: Raw OHLCVA
        ax.add_patch(FancyBboxPatch((0.10, 0.35), 2.15, 2.75, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=pfill, edgecolor="#94A3B8", lw=0.9, ls="--"))
        ax.text(1.17, 2.86, "1. Candlestick Input", fontsize=9.6, fontweight="bold", ha="center", color=C_INK)
        _draw_mini_candlesticks(ax, 0.28, 0.88, 1.78, 1.72)
        ax.text(1.17, 0.56, r"$\mathbf{X}_{1:L} \in \mathbb{R}^{L \times 6}$ (OHLCVA)", fontsize=8.6, ha="center", color=C_MUTED)

        # Stage 2: BSQ Hierarchical Tokenizer
        ax.annotate("", xy=(2.62, 1.72), xytext=(2.28, 1.72),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.24", lw=1.15, color=C_INK))
        ax.add_patch(FancyBboxPatch((2.65, 0.35), 2.75, 2.75, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=pfill, edgecolor="#94A3B8", lw=0.9, ls="--"))
        ax.text(4.02, 2.86, "2. BSQ Hierarchical Tokenizer", fontsize=9.6, fontweight="bold", ha="center", color=C_INK)
        ax.text(4.02, 2.50, "Binary Spherical Quantization", fontsize=8.2, ha="center", color=C_MUTED)

        # Draw 2x6 coarse/fine discrete subword grid
        gx0 = 2.98
        for col_i in range(6):
            ax.add_patch(Rectangle((gx0 + col_i * 0.36, 1.72), 0.31, 0.42, facecolor="#DBEAFE", edgecolor=C_BLUE, lw=0.8))
            ax.text(gx0 + col_i * 0.36 + 0.155, 1.93, rf"$s_1^{{({col_i+1})}}$", fontsize=7.6, ha="center", va="center", color=C_INK)
            ax.add_patch(Rectangle((gx0 + col_i * 0.36, 1.10), 0.31, 0.42, facecolor="#E0F2FE", edgecolor=C_SKY, lw=0.8))
            ax.text(gx0 + col_i * 0.36 + 0.155, 1.31, rf"$s_2^{{({col_i+1})}}$", fontsize=7.6, ha="center", va="center", color=C_INK)
        ax.text(4.02, 0.62, r"Coarse $s_1$ (trend) + Fine $s_2$ (residual)", fontsize=8.3, ha="center", color=C_INK)

        # Stage 3: Causal Transformer Predictor
        ax.annotate("", xy=(5.78, 1.72), xytext=(5.43, 1.72),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.24", lw=1.15, color=C_INK))
        ax.add_patch(FancyBboxPatch((5.82, 0.35), 2.58, 2.75, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=pfill, edgecolor="#94A3B8", lw=0.9, ls="--"))
        ax.text(7.11, 2.86, "3. Autoregressive Predictor", fontsize=9.6, fontweight="bold", ha="center", color=C_INK)
        for ly, ltxt in [(2.12, "Causal Self-Attention × N"), (1.50, r"Coarse Head $P(s_{1,t+1})$"), (0.90, r"Cross-Attn Fine Head $P(s_{2,t+1}|s_1)$")]:
            ax.add_patch(FancyBboxPatch((6.02, ly - 0.22), 2.18, 0.44, boxstyle="round,pad=0.02,rounding_size=0.04",
                                        facecolor="#EEF4FA", edgecolor=C_BLUE, lw=0.85))
            ax.text(7.11, ly, ltxt, fontsize=8.1, ha="center", va="center", color=C_INK)

        # Stage 4: Limitation vs Our Extension
        ax.annotate("", xy=(8.78, 1.72), xytext=(8.43, 1.72),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.24", lw=1.15, color=C_INK))
        ax.add_patch(FancyBboxPatch((8.82, 1.82), 2.46, 1.28, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#FEF2F2", edgecolor=C_VERM, lw=0.95))
        ax.text(10.05, 2.82, "Upstream Default", fontsize=9.2, fontweight="bold", ha="center", color=C_VERM)
        ax.text(10.05, 2.40, "• Averages paths to 1 scalar\n• Full-window norm leak", fontsize=8.1, ha="center", va="center", color=C_INK)

        ax.add_patch(FancyBboxPatch((8.82, 0.35), 2.46, 1.28, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#ECFDF5", edgecolor=C_GREEN, lw=1.0))
        ax.text(10.05, 1.36, "Our Adaptation", fontsize=9.2, fontweight="bold", ha="center", color=C_GREEN)
        ax.text(10.05, 0.86, "• History-only causal FT\n• 32-path MC tail distribution", fontsize=8.1, ha="center", va="center", color=C_INK)
        return fig

    _save_dual(_draw, "fig_rw1_kronos")


def render_fig_rw2_agents_deepfund():
    """Slide 4 Related Work II schematic: TradingAgents workflow & DeepFund point-in-time protocol."""
    from matplotlib.patches import FancyBboxPatch

    def _draw(plt, bg):
        plt.rcParams["mathtext.fontset"] = "cm"
        fig, ax = plt.subplots(figsize=(11.4, 3.45), dpi=300)
        ax.set_xlim(0, 11.4)
        ax.set_ylim(0, 3.45)
        ax.axis("off")

        pfill = "#FFFFFF" if bg == C_PAPER else "#F8FAFC"
        # Left Panel: TradingAgents
        ax.add_patch(FancyBboxPatch((0.10, 0.20), 5.42, 3.08, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=pfill, edgecolor="#94A3B8", lw=0.9, ls="--"))
        ax.text(0.26, 3.02, "(a) TradingAgents Framework (Xiao et al., 2025)", fontsize=9.8, fontweight="bold", color=C_INK)

        for ay, albl in [(2.42, "Tech Analyst"), (1.82, "Fund. Analyst"), (1.22, "News Analyst")]:
            ax.add_patch(FancyBboxPatch((0.28, ay - 0.21), 1.26, 0.42, boxstyle="round,pad=0.02,rounding_size=0.04",
                                        facecolor="#EEF4FA", edgecolor=C_BLUE, lw=0.8))
            ax.text(0.91, ay, albl, fontsize=8.1, ha="center", va="center", color=C_INK)
            ax.annotate("", xy=(1.90, 1.82), xytext=(1.56, ay),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.85, color="#64748B"))

        ax.add_patch(FancyBboxPatch((1.94, 1.24), 1.62, 1.16, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=C_SOFT, edgecolor=C_GOLD, lw=1.0))
        ax.text(2.75, 2.12, "Bull ↔ Bear", fontsize=9.0, fontweight="bold", ha="center", color=C_INK)
        ax.text(2.75, 1.72, "Multi-Round\nText Debate", fontsize=8.0, ha="center", va="center", color=C_MUTED)

        ax.annotate("", xy=(3.95, 1.82), xytext=(3.59, 1.82),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", lw=1.0, color=C_INK))
        ax.add_patch(FancyBboxPatch((3.98, 1.38), 1.32, 0.88, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#EEF4FA", edgecolor=C_INK, lw=0.9))
        ax.text(4.64, 1.94, "Trader / Risk", fontsize=8.6, fontweight="bold", ha="center", color=C_INK)
        ax.text(4.64, 1.60, "Buy / Hold / Sell", fontsize=7.9, ha="center", color=C_MUTED)

        ax.text(2.81, 0.54, "Limitation: No return distribution / CVaR; runs full debate on 100% of stocks",
                fontsize=7.8, fontweight="bold", color=C_VERM, ha="center")

        # Right Panel: DeepFund Benchmark Protocol
        ax.add_patch(FancyBboxPatch((5.84, 0.20), 5.46, 3.08, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=pfill, edgecolor="#94A3B8", lw=0.9, ls="--"))
        ax.text(6.00, 3.02, "(b) DeepFund Anti-Leakage Benchmark (NeurIPS 2025)", fontsize=9.8, fontweight="bold", color=C_INK)

        # Leaky timeline (top)
        ax.text(6.02, 2.44, "× Leaky Setup:", fontsize=8.5, fontweight="bold", color=C_VERM, va="center")
        ax.plot([7.55, 11.05], [2.44, 2.44], color=C_VERM, lw=1.2)
        for tx, tlbl in [(7.80, "Mar 31\nQ1 End"), (9.35, "Apr 10 Trade\n(uses Q1 + 'NVDA')"), (10.75, "May 1\n10-Q Filed")]:
            ax.scatter([tx], [2.44], color=C_VERM, s=26, zorder=5)
            ax.text(tx, 2.12, tlbl, fontsize=7.5, ha="center", va="top", color=C_INK)
        ax.annotate("", xy=(9.38, 2.50), xytext=(10.72, 2.50),
                    arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.28", lw=1.0, color=C_VERM, ls="--"))
        ax.text(10.05, 2.77, "Look-ahead!", fontsize=7.5, fontweight="bold", color=C_VERM, ha="center")

        # Strict PIT timeline (bottom)
        ax.text(6.02, 1.16, "+ Our Protocol:", fontsize=8.5, fontweight="bold", color=C_GREEN, va="center")
        ax.plot([7.55, 11.05], [1.16, 1.16], color=C_GREEN, lw=1.3)
        for tx, tlbl in [(7.85, "Filed <= T-1\n(Entity Masked)"), (9.40, "T-1 Close\nSignal & Debate"), (10.75, "T Open\nFill (15 bps)")]:
            ax.scatter([tx], [1.16], color=C_GREEN, s=28, zorder=5)
            ax.text(tx, 0.82, tlbl, fontsize=7.6, ha="center", va="top", color=C_INK)
        return fig

    _save_dual(_draw, "fig_rw2_agents_deepfund")


def render_fig00_architecture():
    """Authentic NeurIPS Paper Architecture Diagram (replacing generic UI boxes with signal & math visuals)."""
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

    def _draw(plt, bg):
        plt.rcParams["mathtext.fontset"] = "cm"
        fig, ax = plt.subplots(figsize=(11.8, 4.15), dpi=300)
        ax.set_xlim(0, 11.8)
        ax.set_ylim(0, 4.15)
        ax.axis("off")

        pfill = "#FFFFFF" if bg == C_PAPER else "#F8FAFC"

        def stage_frame(x, y, w, h, label):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        facecolor=pfill, edgecolor="#94A3B8", lw=0.9, linestyle="--"))
            ax.text(x + 0.12, y + h - 0.20, label, fontsize=9.5, fontweight="bold", color=C_INK, va="center")

        def orth_arrow(pts, color=C_INK, lw=1.15, ls="-"):
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if len(pts) > 2:
                ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls)
            ax.annotate("", xy=pts[-1], xytext=pts[-2],
                        arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.23", lw=lw, color=color, ls=ls))

        # --- Stage (a): Point-in-Time Inputs (<= t) ---
        stage_frame(0.08, 0.12, 2.35, 3.90, "(a) Point-in-Time Inputs")
        _draw_mini_candlesticks(ax, 0.24, 2.34, 2.02, 1.20)
        ax.text(1.25, 2.13, r"120d OHLCVA ($\mu_{1:L}, \sigma_{1:L}$ only)", fontsize=8.0, color=C_MUTED, ha="center")

        ax.add_patch(FancyBboxPatch((0.24, 0.30), 2.02, 1.50, boxstyle="round,pad=0.02,rounding_size=0.04",
                                    facecolor=C_SOFT, edgecolor="#94A3B8", lw=0.85))
        ax.text(1.25, 1.58, "SEC EDGAR (Filed ≤ t)", fontsize=8.6, fontweight="bold", color=C_INK, ha="center")
        ax.text(1.25, 1.14, "• 10-K/10-Q standalone Q4\n• 15d Form 8-K events\n• Regex entity mask [T_i]",
                fontsize=7.6, color=C_INK, ha="center", va="center")
        ax.text(1.25, 0.48, r"Fundamental score $f_i \in [-1,1]$", fontsize=7.8, color=C_BLUE, fontweight="bold", ha="center")

        # --- Stage (b): Causal Kronos-FT & 32-Path Rollout ---
        stage_frame(2.68, 1.58, 3.12, 2.44, "(b) Causal 32-Path Distribution")
        for ly, ltxt in [(3.36, "BSQ Tokenizer (FT)"), (2.92, "Causal Transformer (TF + Mask Fix)")]:
            ax.add_patch(FancyBboxPatch((2.84, ly - 0.16), 2.80, 0.32, boxstyle="round,pad=0.02,rounding_size=0.04",
                                        facecolor="#EEF4FA", edgecolor=C_BLUE, lw=0.85))
            ax.text(4.24, ly, ltxt, fontsize=7.9, fontweight="bold", color=C_INK, ha="center", va="center")

        _draw_mini_fan_and_tail(ax, 2.86, 1.90, 2.58, 0.78)
        ax.text(4.24, 1.64, r"$M=32 \rightarrow (\hat{\mu}_i,\, \hat{p}_i,\, \hat{\sigma}_i,\, z_\sigma,\, \mathrm{CVaR}_{5\%,i})$",
                fontsize=7.8, color=C_INK, ha="center", va="bottom")

        # Lower pass-through summary box under Stage (b)
        ax.add_patch(FancyBboxPatch((2.68, 0.12), 3.12, 1.24, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor=pfill, edgecolor="#94A3B8", lw=0.9, linestyle="--"))
        ax.text(2.80, 1.16, "Anonymized Multimodal State", fontsize=9.0, fontweight="bold", color=C_INK, va="center")
        ax.text(4.24, 0.60, "Combines blind SEC ratios, technicals,\nand 32-path tail-risk quantiles",
                fontsize=8.0, color=C_MUTED, ha="center", va="center")

        orth_arrow([(2.43, 3.05), (2.68, 3.05)])
        orth_arrow([(2.43, 0.95), (2.68, 0.95)])
        orth_arrow([(4.24, 1.58), (4.24, 1.36)])

        # --- Stage (c): Conflict & Uncertainty Gate ---
        stage_frame(6.05, 0.12, 3.22, 3.90, "(c) Conflict-Gated LLM Routing")
        # Decision Diamond
        cx, cy, rx, ry = 6.72, 2.12, 0.54, 0.46
        diamond = Polygon([(cx - rx, cy), (cx, cy + ry), (cx + rx, cy), (cx, cy - ry)],
                          closed=True, facecolor="#FEF3C7", edgecolor=C_GOLD, lw=1.2)
        ax.add_patch(diamond)
        ax.text(cx, cy + 0.09, "Gate", fontsize=8.4, fontweight="bold", color=C_INK, ha="center", va="center")
        ax.text(cx, cy - 0.11, r"$\mathrm{clash}\vee z_\sigma$", fontsize=7.3, color=C_INK, ha="center", va="center")

        orth_arrow([(5.80, 2.25), (6.18, 2.12)])
        orth_arrow([(5.80, 0.85), (5.98, 0.85), (5.98, 2.12), (6.18, 2.12)])

        # Top branch: Fast Synthesis (1 call)
        orth_arrow([(cx, cy + ry), (cx, 3.18), (7.42, 3.18)], color=C_GREEN)
        ax.text(6.72, 3.33, "Aligned (0)", fontsize=7.6, fontweight="bold", color=C_GREEN, ha="center")
        ax.add_patch(FancyBboxPatch((7.44, 2.74), 1.68, 0.86, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#ECFDF5", edgecolor=C_GREEN, lw=1.0))
        ax.text(8.28, 3.30, "Fast Synthesis", fontsize=8.7, fontweight="bold", color=C_INK, ha="center")
        ax.text(8.28, 2.96, "Gemini Flash (1× call)", fontsize=7.7, color=C_MUTED, ha="center")

        # Bottom branch: 3-Step Adversarial Debate (3 calls)
        orth_arrow([(cx, cy - ry), (cx, 1.00), (7.42, 1.00)], color=C_VERM)
        ax.text(6.72, 0.78, "Conflict (1)", fontsize=7.6, fontweight="bold", color=C_VERM, ha="center")
        ax.add_patch(FancyBboxPatch((7.44, 0.30), 1.68, 1.98, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#FFF7ED", edgecolor=C_VERM, lw=1.0))
        ax.text(8.28, 2.08, "3-Step Debate (3×)", fontsize=8.5, fontweight="bold", color=C_VERM, ha="center")
        for by, blbl, bcol in [(1.66, "1. Bull (Upside Q95)", C_GREEN),
                               (1.14, "2. Bear (5% CVaR)", C_VERM),
                               (0.60, "3. Risk Judge (Veto)", C_BLUE)]:
            ax.add_patch(FancyBboxPatch((7.55, by - 0.18), 1.46, 0.36, boxstyle="round,pad=0.01,rounding_size=0.03",
                                        facecolor="#FFFFFF", edgecolor=bcol, lw=0.8))
            ax.text(8.28, by, blbl, fontsize=7.4, fontweight="bold", color=C_INK, ha="center", va="center")

        # --- Stage (d): Constrained Portfolio Optimization (T+1 Open) ---
        stage_frame(9.52, 0.12, 2.20, 3.90, "(d) Risk-Capped Sizing")
        orth_arrow([(9.12, 3.18), (9.34, 3.18), (9.34, 2.65), (9.52, 2.65)])
        orth_arrow([(9.12, 1.14), (9.34, 1.14), (9.34, 2.25), (9.52, 2.25)])

        ax.add_patch(FancyBboxPatch((9.66, 2.18), 1.92, 1.32, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=C_SOFT, edgecolor=C_INK, lw=0.95))
        ax.text(10.62, 3.24, "CVaR-Penalized Score", fontsize=8.4, fontweight="bold", color=C_INK, ha="center")
        ax.text(10.62, 2.74, r"$w_i \propto \frac{c_i\,\alpha_i}{\hat{\sigma}_i^2 + \lambda\,\mathrm{CVaR}_{+,i}^2}$",
                fontsize=10.2, color=C_INK, ha="center", va="center")
        ax.text(10.62, 2.32, r"$w_i \leq w_{\max},\ \sum_{g} w_i \leq s_{\max}$", fontsize=7.8, color=C_MUTED, ha="center")

        # Mini stacked sector allocation bar
        ax.text(10.62, 1.88, "Sector-Capped Weights", fontsize=8.1, fontweight="bold", color=C_INK, ha="center")
        sx = 9.70
        for sw, scol, slbl in [(0.48, C_BLUE, "Fin"), (0.40, C_GREEN, "IT"), (0.38, C_SKY, "Stap"), (0.34, C_GOLD, "HC"), (0.24, "#CBD5E1", "")]:
            ax.add_patch(Rectangle((sx, 1.44), sw, 0.28, facecolor=scol, edgecolor="#FFFFFF", lw=0.7))
            if slbl:
                ax.text(sx + sw / 2, 1.58, slbl, fontsize=6.8, color="#FFFFFF", fontweight="bold", ha="center", va="center")
            sx += sw

        ax.add_patch(FancyBboxPatch((9.66, 0.34), 1.92, 0.86, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#EEF4FA", edgecolor=C_BLUE, lw=0.9))
        ax.text(10.62, 0.92, "T+1 Open Execution", fontsize=8.5, fontweight="bold", color=C_INK, ha="center")
        ax.text(10.62, 0.56, "15 bps drift-adj. turnover", fontsize=7.7, color=C_MUTED, ha="center")
        orth_arrow([(10.62, 1.42), (10.62, 1.22)])
        return fig

    _save_dual(_draw, "fig00_method_architecture")


def render_fig01_pit_fundamentals():
    import pandas as pd
    ctx_p = OUTPUT_DIR / "pit_multimodal_context.parquet"
    if not ctx_p.exists():
        return
    df_ctx = pd.read_parquet(ctx_p)
    latest = df_ctx.sort_values("date").groupby("anon_ticker").tail(1).sort_values("pit_rev_yoy_pct", ascending=True).copy()
    latest["short_id"] = latest["anon_ticker"].str.replace("TECH_ASSET_", "T", regex=False)

    def _draw(plt, bg):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=300)
        vals = latest["pit_rev_yoy_pct"].fillna(0.0)
        cols = [C_VERM if v < 0 else C_BLUE for v in vals]
        ax1.barh(latest["short_id"], vals, color=cols, alpha=0.88, height=0.72)
        ax1.axvline(0, color=C_INK, linewidth=0.85)
        ax1.set_title("(a) Point-in-Time Revenue YoY", fontsize=10.8, fontweight="bold", pad=7)
        ax1.set_xlabel("YoY Growth (%)", fontsize=9.8)
        ax1.tick_params(axis="y", labelsize=8.0)
        ax1.tick_params(axis="x", labelsize=8.8)
        ax1.grid(True, axis="x", linestyle=":", alpha=0.45)

        xv_all = latest["pit_op_margin_pct"].fillna(0.0).values
        yv_all = latest["pit_rd_intensity_pct"].fillna(0.0).values
        ax2.scatter(xv_all, yv_all, c=C_GREEN, s=52, alpha=0.88, edgecolors=C_INK, linewidths=0.55)

        # Label only extreme outer points with collision avoidance
        placed = []
        cand = latest.sort_values("pit_op_margin_pct", ascending=False)
        for _, r in cand.iterrows():
            xv, yv = float(r["pit_op_margin_pct"] or 0.0), float(r["pit_rd_intensity_pct"] or 0.0)
            if xv >= 46.0 or yv >= 27.0 or xv <= 5.0:
                if any(abs(xv - px) < 9.0 and abs(yv - py) < 3.5 for px, py in placed):
                    continue
                placed.append((xv, yv))
                dx = -24 if xv > 52 else 5
                ax2.annotate(r["short_id"], (xv, yv), fontsize=8.0, fontweight="bold",
                             xytext=(dx, 4), textcoords="offset points", color=C_INK)

        ax2.set_xlim(min(-5.0, float(xv_all.min()) - 5.0), max(72.0, float(xv_all.max()) + 10.0))
        ax2.set_ylim(-1.5, max(38.0, float(yv_all.max()) + 5.0))
        ax2.set_title("(b) Operating Margin vs. R&D", fontsize=10.8, fontweight="bold", pad=7)
        ax2.set_xlabel("Operating Margin (%)", fontsize=9.8)
        ax2.set_ylabel("R&D / Revenue (%)", fontsize=9.8)
        ax2.tick_params(labelsize=8.8)
        ax2.grid(True, linestyle=":", alpha=0.45)
        plt.tight_layout()
        return fig

    _save_dual(_draw, "fig01_pit_fundamentals")


def render_fig02_loss_and_fan():
    import numpy as np
    s2_p = OUTPUT_DIR / "stage2_kronos_summary.json"
    fan_p = OUTPUT_DIR / "fan_chart_examples.json"
    if not (s2_p.exists() and fan_p.exists()):
        return
    s2 = json.loads(s2_p.read_text(encoding="utf-8"))
    hist = s2["training_history"]
    fans = json.loads(fan_p.read_text(encoding="utf-8"))

    def _draw(plt, bg):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=300)
        val_l = hist["predictor_val_horizon_loss"]
        tr_l = hist.get("predictor_train_loss", [])
        ax1.plot(range(len(val_l)), val_l, marker="o", markersize=4.8, linewidth=2.1, color=C_BLUE, label="Val (5-day)")
        if tr_l:
            ax1.plot(range(1, len(tr_l) + 1), tr_l, marker="s", markersize=4.2, linestyle="--", linewidth=1.7, color=C_GRAY, label="Train")
        ax1.set_title("(a) Causal Fine-Tuning Loss", fontsize=10.8, fontweight="bold", pad=7)
        ax1.set_xlabel("Epoch (0 = Zero-Shot)", fontsize=9.8)
        ax1.set_ylabel("Cross-Entropy", fontsize=9.8)
        ax1.tick_params(labelsize=8.8)
        ax1.grid(True, linestyle=":", alpha=0.45)
        ax1.legend(frameon=False, fontsize=8.8, loc="upper right")

        if fans:
            ex = next(iter(fans.values()))
            paths_arr = np.array(ex["close_paths"])
            spot_p = ex["spot_close"]
            x_steps = np.arange(0, paths_arr.shape[1] + 1)
            full_p = np.column_stack([np.full(paths_arr.shape[0], spot_p), paths_arr])
            for pid in range(full_p.shape[0]):
                ax2.plot(x_steps, full_p[pid], color=C_SKY, alpha=0.20, linewidth=0.8)
            q05, q25, q50, q75, q95 = np.percentile(full_p, [5, 25, 50, 75, 95], axis=0)
            ax2.fill_between(x_steps, q05, q95, color=C_BLUE, alpha=0.13, label="90% PI")
            ax2.fill_between(x_steps, q25, q75, color=C_BLUE, alpha=0.27, label="50% PI")
            ax2.plot(x_steps, q50, color=C_BLUE, linewidth=2.2, marker="o", markersize=4.5, label="Median")
            ax2.scatter([paths_arr.shape[1]], [ex["realized_close_5d"]], color=C_VERM, marker="D", s=48, zorder=6, label="Realized")
            sid = str(ex["anon_ticker"]).replace("TECH_ASSET_", "T")
            ax2.set_title(f"(b) 32-Path Forecast ({sid})", fontsize=10.8, fontweight="bold", pad=7)
            ax2.set_xlabel("Horizon (Trading Days)", fontsize=9.8)
            ax2.set_ylabel("Price ($)", fontsize=9.8)
            ax2.tick_params(labelsize=8.8)
            ax2.grid(True, linestyle=":", alpha=0.45)
            ax2.legend(frameon=False, fontsize=8.3, loc="best", ncol=2)
        plt.tight_layout()
        return fig

    _save_dual(_draw, "fig02_kronos_loss_and_mc_fan")


def render_fig03_zeroshot_vs_ft():
    import random
    import numpy as np
    import pandas as pd
    import torch
    from src.stage2_kronos_finetune_mc32 import (
        STAGE2_CFG, patch_kronos_causal_cross_attention, build_causal_windows,
        fast_mc_sample_paths, summarize_mc_paths, evaluate_top5_strategy,
    )

    sig_p = OUTPUT_DIR / "kronos_mc32_signals_full.parquet"
    if not sig_p.exists():
        return
    df_sig = pd.read_parquet(sig_p)
    df_sig["date"] = pd.to_datetime(df_sig["date"]).dt.tz_localize(None)
    df_sig["exec_exit_date"] = pd.to_datetime(df_sig["exec_exit_date"]).dt.tz_localize(None)
    df_test_ft = df_sig[df_sig["split"] == "test"].copy().reset_index(drop=True)
    df_test_ft["risk_adj_score"] = df_test_ft["mu_5d"] / (df_test_ft["sigma_5d"] + 0.01) + 0.25 * df_test_ft["cvar_5pct_5d"]

    zs_cache = OUTPUT_DIR / "kronos_zeroshot_test_signals.parquet"
    if zs_cache.exists():
        df_test_zs = pd.read_parquet(zs_cache)
        df_test_zs["date"] = pd.to_datetime(df_test_zs["date"]).dt.tz_localize(None)
        df_test_zs["exec_exit_date"] = pd.to_datetime(df_test_zs["exec_exit_date"]).dt.tz_localize(None)
    else:
        if str(VENDOR_KRONOS_DIR) not in sys.path:
            sys.path.insert(0, str(VENDOR_KRONOS_DIR))
        patch_kronos_causal_cross_attention()
        from model import Kronos, KronosTokenizer
        cfg = STAGE2_CFG
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg["seed"])
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        use_amp = torch.cuda.is_available()
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        df_raw = pd.read_parquet(DATA_RAW_DIR / "us_tech20_ohlcv_raw.parquet")
        df_raw["timestamps"] = pd.to_datetime(df_raw["timestamps"]).dt.tz_localize(None)
        t2a = json.loads((DATA_ANON_DIR / "anon_mapping_secret.json").read_text(encoding="utf-8"))["ticker_to_anon"]
        splits = build_causal_windows(df_raw, t2a, cfg)
        local_tok = fetch_hf_mirror_repo(cfg["pretrained_tokenizer"])
        local_sm = fetch_hf_mirror_repo(cfg["pretrained_model"])
        tok_zs = KronosTokenizer.from_pretrained(local_tok).to(device).eval()
        mod_zs = Kronos.from_pretrained(local_sm).to(device).eval()
        paths_zs = fast_mc_sample_paths(tok_zs, mod_zs, splits["test"], cfg, mc_samples=8, device=device, use_amp=use_amp, amp_dtype=amp_dtype)
        df_test_zs, _ = summarize_mc_paths(paths_zs, splits["test"]["meta"])
        df_test_zs.to_parquet(zs_cache, index=False)
        del mod_zs, tok_zs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cbps = STAGE2_CFG["cost_bps"]
    _, nav_zs = evaluate_top5_strategy(df_test_zs, "mu_5d", cbps)
    _, nav_ft_mean = evaluate_top5_strategy(df_test_ft, "mu_5d", cbps)
    _, nav_ft_risk = evaluate_top5_strategy(df_test_ft, "risk_adj_score", cbps)

    unique_dates = sorted(df_test_ft["date"].unique())
    rebal_dates = unique_dates[::5]
    cur_vals = {tk: 1.0 / 20.0 for tk in sorted(df_test_ft["ticker"].unique())}
    bh_nav = [1.0 - 0.5 * (cbps / 10000.0)]
    bh_dates = [rebal_dates[0]]
    for d in rebal_dates:
        sub = df_test_ft[df_test_ft["date"] == d]
        rmap = dict(zip(sub["ticker"], sub["exec_open_ret_5d"]))
        prev_tot = sum(cur_vals.values())
        for tk in cur_vals:
            cur_vals[tk] *= (1.0 + float(rmap.get(tk, 0.0)))
        wk_r = (sum(cur_vals.values()) - prev_tot) / max(prev_tot, 1e-8)
        bh_nav.append(bh_nav[-1] * (1.0 + wk_r))
        bh_dates.append(pd.Timestamp(sub["exec_exit_date"].iloc[0]))
    bh_series = pd.Series(bh_nav, index=bh_dates)

    def _draw(plt, bg):
        fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=300)
        ax.plot(nav_ft_mean.index, nav_ft_mean.values, color=C_GREEN, linestyle="-.", linewidth=2.0, label="FT Mean")
        ax.plot(nav_ft_risk.index, nav_ft_risk.values, color=C_BLUE, linestyle="-", linewidth=2.5, label="FT + MC-32 Risk")
        ax.plot(bh_series.index, bh_series.values, color=C_GRAY, linestyle="--", linewidth=1.6, label="Equal-Weight")
        ax.plot(nav_zs.index, nav_zs.values, color=C_VERM, linestyle=":", linewidth=1.9, label="Zero-Shot")
        ax.set_title("Forecasting Ablation (2026 Out-of-Sample)", fontsize=11, fontweight="bold", pad=7)
        ax.set_ylabel("Cumulative Wealth", fontsize=10)
        ax.tick_params(axis="x", rotation=18, labelsize=8.8)
        ax.tick_params(axis="y", labelsize=9.0)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(frameon=False, loc="upper left", fontsize=9.0, ncol=2)
        plt.tight_layout()
        return fig

    _save_dual(_draw, "fig03_kronos_zeroshot_vs_ft")


def render_fig04_scaling_and_calibration():
    import pandas as pd
    sc_p = OUTPUT_DIR / "kronos_scaling_comparison.csv"
    s3_p = OUTPUT_DIR / "stage3_scaling_calibration.json"
    if not (sc_p.exists() and s3_p.exists()):
        return
    df_sc = pd.read_csv(sc_p)
    s3 = json.loads(s3_p.read_text(encoding="utf-8"))
    df_rel = pd.DataFrame(s3["calibration_bins"])
    ece_val = float(s3["ece_32path"])

    def _draw(plt, bg):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=300)
        lbls = ["4.1M\nZS", "24.7M\nZS", "24.7M\nFT", "102.3M\nZS", "102.3M\nFT"]
        cols = [C_GRAY, "#E69F00", C_GREEN, C_SKY, C_BLUE]
        vals = df_sc["样本外RankIC"].values
        bars = ax1.bar(lbls, vals, color=cols, width=0.50, alpha=0.92)
        ax1.axhline(0.0, color=C_INK, linewidth=0.85)
        for b, val in zip(bars, vals):
            yp = val + 0.0035 if val >= 0 else val - 0.0095
            ax1.text(b.get_x() + b.get_width() / 2, yp, f"{val:+.3f}", ha="center", fontsize=8.3, fontweight="bold", color=C_INK)
        ax1.set_ylim(min(-0.068, float(vals.min()) - 0.022), max(0.105, float(vals.max()) + 0.020))
        ax1.set_title("(a) Model Scaling & Fine-Tuning", fontsize=10.8, fontweight="bold", pad=7)
        ax1.set_ylabel("Out-of-Sample RankIC", fontsize=9.8)
        ax1.tick_params(labelsize=8.8)
        ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

        ax2.plot([0, 1], [0, 1], linestyle="--", color=C_GRAY, linewidth=1.3, label="Perfect")
        ax2.plot(df_rel["avg_pred_prob"], df_rel["empirical_win_freq"], marker="o", markersize=5.0,
                 linewidth=2.2, color=C_BLUE, label=f"32-Path (ECE={ece_val:.2f})")
        ax2.set_title("(b) Win-Rate Calibration", fontsize=10.8, fontweight="bold", pad=7)
        ax2.set_xlabel("Predicted P(r > 0)", fontsize=9.8)
        ax2.set_ylabel("Empirical Win Rate", fontsize=9.8)
        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.tick_params(labelsize=8.8)
        ax2.grid(True, linestyle=":", alpha=0.45)
        ax2.legend(frameon=False, loc="upper left", fontsize=8.8)
        plt.tight_layout()
        return fig

    _save_dual(_draw, "fig04_scaling_and_calibration")


def render_fig05_ablation_nav():
    import pandas as pd
    nav_p = OUTPUT_DIR / "ablation_nav_curves.parquet"
    if not nav_p.exists():
        return
    df_nav = pd.read_parquet(nav_p)
    df_nav["date"] = pd.to_datetime(df_nav["date"])

    specs = [
        ("M2_融合策略(Ours)", "Ours", C_BLUE, "-", 2.6),
        ("B2_仅Kronos概率选股", "Kronos-FT", C_GREEN, "-.", 1.9),
        ("M1_简单拼接均值预测", "Naive-Concat", C_PURPLE, ":", 1.8),
        ("B3_原版TradingAgents", "TradingAgents", C_VERM, "--", 1.8),
        ("B1b_传统技术指标动量", "Momentum", "#E69F00", ":", 1.5),
        ("B1a_20股等权买入持有", "Equal-Weight", C_GRAY, "--", 1.5),
    ]

    def _draw(plt, bg):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 5.2), dpi=300, gridspec_kw={"height_ratios": [2.0, 1.0]}, sharex=True)
        for k_cn, lbl, col, ls, lw in specs:
            ncol = f"nav_{k_cn}"
            dcol = f"dd_{k_cn}"
            if ncol not in df_nav.columns:
                continue
            ax1.plot(df_nav["date"], df_nav[ncol], color=col, linestyle=ls, linewidth=lw, label=lbl)
            ax2.plot(df_nav["date"], df_nav[dcol] * 100.0, color=col, linestyle=ls, linewidth=max(1.2, lw - 0.5))
            if k_cn == "M2_融合策略(Ours)":
                ax2.fill_between(df_nav["date"], df_nav[dcol] * 100.0, 0.0, color=col, alpha=0.14)

        ax1.set_title("Tech-20 Portfolio Ablation (T+1 Open, Net 15 bps)", fontsize=11, fontweight="bold", pad=7)
        ax1.set_ylabel("Cumulative Wealth", fontsize=9.8)
        ax1.grid(True, linestyle=":", alpha=0.45)
        ax1.legend(frameon=False, loc="upper left", fontsize=8.8, ncol=3)
        ax2.set_ylabel("Drawdown (%)", fontsize=9.8)
        ax2.tick_params(axis="x", rotation=15, labelsize=8.8)
        ax2.grid(True, linestyle=":", alpha=0.45)
        plt.tight_layout()
        return fig

    _save_dual(_draw, "fig05_ablation_nav_and_drawdown")


def render_fig06_bias_and_cost():
    import pandas as pd
    bias_p = OUTPUT_DIR / "memory_bias_real_vs_anon.csv"
    rt_p = OUTPUT_DIR / "routing_efficiency.json"
    if not (bias_p.exists() and rt_p.exists()):
        return
    df_b = pd.read_csv(bias_p).sort_values("实名偏见偏移量", ascending=True)
    rt = json.loads(rt_p.read_text(encoding="utf-8"))

    def _draw(plt, bg):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})
        vals = df_b["实名偏见偏移量"].values
        span = max(float(abs(vals).max()), 0.01)
        cols = [C_VERM if v > 0 else C_BLUE for v in vals]
        bars1 = ax1.barh(df_b["ticker"], vals, color=cols, alpha=0.88, height=0.66)
        ax1.axvline(0.0, color=C_INK, linewidth=0.9)
        ax1.set_xlim(min(-0.26 * span, float(vals.min()) - 0.24 * span), float(vals.max()) + 0.24 * span)
        for b, v in zip(bars1, vals):
            off = 0.03 * span if v >= 0 else -0.03 * span
            ha = "left" if v >= 0 else "right"
            ax1.text(v + off, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=8.0, color=C_INK)
        ax1.set_title("(a) Entity Memorization Bias", fontsize=10.8, fontweight="bold", pad=7)
        ax1.set_xlabel("Conviction Shift (Real - Anon)", fontsize=9.8)
        ax1.tick_params(labelsize=8.8)
        ax1.grid(True, axis="x", linestyle=":", alpha=0.45)

        full_c = int(rt["unrouted_full_debate_calls"])
        act_c = int(rt["actual_api_calls"])
        sv = float(rt["api_call_reduction_pct"])
        bars2 = ax2.bar(["Unrouted\n3-Step", "Gated\n(Ours)"], [full_c, act_c], color=[C_GRAY, C_BLUE], width=0.46)
        for idx, b in enumerate(bars2):
            lbl = f"{int(b.get_height())}" if idx == 0 else f"{int(b.get_height())} (-{sv:.0f}%)"
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + full_c * 0.025, lbl,
                     ha="center", fontsize=9.0, fontweight="bold", color=C_INK)
        ax2.set_ylim(0, full_c * 1.18)
        ax2.set_title("(b) Inference API Calls", fontsize=10.8, fontweight="bold", pad=7)
        ax2.set_ylabel("Total LLM Calls", fontsize=9.8)
        ax2.tick_params(labelsize=9.0)
        ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
        plt.tight_layout()
        return fig

    _save_dual(_draw, "fig06_memory_bias_and_api_savings")


def render_fig07_multisector50():
    import pandas as pd
    nav50_p = OUTPUT_DIR / "multisector50_nav_curves.parquet"
    sec_p = OUTPUT_DIR / "multisector50_sector_attribution.csv"
    if not (nav50_p.exists() and sec_p.exists()):
        return
    df_nav = pd.read_parquet(nav50_p)
    df_nav["date"] = pd.to_datetime(df_nav["date"])
    df_sec = pd.read_csv(sec_p).sort_values("组合净收益贡献(pct)", ascending=True)

    styles50 = [
        ("全行业融合系统(Ours+行业限仓)", "Ours", C_BLUE, "-", 2.5),
        ("全行业微调Kronos选股(Top10)", "Kronos-FT", C_GREEN, "-.", 1.8),
        ("全行业原版TradingAgents", "TradingAgents", C_VERM, "--", 1.8),
        ("全行业传统量价动量(Top10)", "Momentum", C_PURPLE, ":", 1.6),
        ("S&P十行业50股等权持有", "Equal-Weight", C_GRAY, "--", 1.5),
    ]

    def _draw(plt, bg):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.0]})
        for k_cn, lbl, col, ls, lw in styles50:
            col_name = f"nav_{k_cn}"
            if col_name in df_nav.columns:
                ax1.plot(df_nav["date"], df_nav[col_name], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax1.set_title("(a) 50-Stock All-Sector Wealth", fontsize=10.8, fontweight="bold", pad=7)
        ax1.set_ylabel("Cumulative Wealth", fontsize=9.8)
        ax1.tick_params(axis="x", rotation=18, labelsize=8.5)
        ax1.tick_params(axis="y", labelsize=8.8)
        ax1.grid(True, linestyle=":", alpha=0.45)
        ax1.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=2)

        sec_lbls = [SECTOR_EN_MAP.get(s, s) for s in df_sec["GICS一级行业"]]
        vals = df_sec["组合净收益贡献(pct)"].values
        span = max(float(abs(vals).max()), 0.5)
        bcols = [C_VERM if v < 0 else C_BLUE for v in vals]
        bars = ax2.barh(sec_lbls, vals, color=bcols, alpha=0.88, height=0.68)
        ax2.axvline(0.0, color=C_INK, linewidth=0.85)
        ax2.set_xlim(min(-0.24 * span, float(vals.min()) - 0.24 * span), max(0.24 * span, float(vals.max()) + 0.24 * span))
        for b, val in zip(bars, vals):
            off = 0.03 * span if val >= 0 else -0.03 * span
            ha = "left" if val >= 0 else "right"
            ax2.text(val + off, b.get_y() + b.get_height() / 2.0, f"{val:+.1f}%", va="center", ha=ha, fontsize=8.0, color=C_INK)
        ax2.set_title("(b) GICS Sector Attribution", fontsize=10.8, fontweight="bold", pad=7)
        ax2.set_xlabel("Net Return Contribution (%)", fontsize=9.8)
        ax2.tick_params(labelsize=8.6)
        ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
        plt.tight_layout()
        return fig

    _save_dual(_draw, "fig07_multisector50_expansion")


def render_all_available_figures():
    render_fig_prob_motivation()
    render_fig_rw1_kronos()
    render_fig_rw2_agents_deepfund()
    render_fig00_architecture()
    render_fig01_pit_fundamentals()
    render_fig02_loss_and_fan()
    render_fig03_zeroshot_vs_ft()
    render_fig04_scaling_and_calibration()
    render_fig05_ablation_nav()
    render_fig06_bias_and_cost()
    render_fig07_multisector50()


if __name__ == "__main__":
    render_all_available_figures()
    print("Rendered available NeurIPS figures successfully.")
