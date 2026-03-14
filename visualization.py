"""
visualization.py — File 5 of 7
Portfolio Analyzer | Visualization Engine

Responsibilities:
  - Correlation heatmap
  - Risk contribution pie chart
  - Return vs Risk scatter plot with Security Market Line (SML)
  - Beta bar chart with market benchmark line
  All charts share a consistent dark theme.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────
DARK_BG = "#0F1117"
CARD_BG = "#1A1D27"
ACCENT  = "#00D4FF"
ACCENT2 = "#FF6B6B"
GREEN   = "#2ECC71"
YELLOW  = "#F39C12"
PURPLE  = "#9B59B6"
TEXT    = "#E8EAF0"
MUTED   = "#6B7280"

ASSET_COLORS = [ACCENT, ACCENT2, GREEN, YELLOW, PURPLE, "#1ABC9C", "#E67E22", "#E91E63"]


def _style_figure(fig, axes):
    """Apply consistent dark theme to a figure and its axes."""
    fig.patch.set_facecolor(DARK_BG)
    ax_list = axes if isinstance(axes, list) else [axes]
    for ax in ax_list:
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(MUTED)


# ─────────────────────────────────────────────
# CHART 1 — Correlation Heatmap
# ─────────────────────────────────────────────

def plot_correlation_heatmap(returns: pd.DataFrame) -> plt.Figure:
    """
    Heatmap of pairwise asset correlations.
    Red = high positive correlation (bad for diversification)
    Blue = low/negative correlation (good for diversification)
    """
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    _style_figure(fig, ax)

    cmap = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        vmin=-1, vmax=1,
        ax=ax,
        linewidths=0.5,
        linecolor=DARK_BG,
        annot_kws={"size": 11, "color": TEXT, "weight": "bold"},
        cbar_kws={"shrink": 0.8},
    )

    ax.set_title("Correlation Matrix", fontsize=13, pad=12, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", color=TEXT)
    plt.setp(ax.get_yticklabels(), rotation=0, color=TEXT)

    # Style the colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors=TEXT, labelsize=8)
    cbar.ax.yaxis.label.set_color(TEXT)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# CHART 2 — Risk Contribution Pie
# ─────────────────────────────────────────────

def plot_risk_contribution(risk_contrib: np.ndarray, tickers: list) -> plt.Figure:
    """
    Pie chart showing each asset's share of total portfolio risk.
    Visually separates weight (size) from risk (colour intensity).
    """
    colors = ASSET_COLORS[:len(tickers)]

    fig, ax = plt.subplots(figsize=(5, 5))
    _style_figure(fig, ax)

    wedges, texts, autotexts = ax.pie(
        risk_contrib,
        labels=tickers,
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        wedgeprops={"edgecolor": DARK_BG, "linewidth": 2.5},
        textprops={"color": TEXT, "fontsize": 10},
        pctdistance=0.75,
    )

    for at in autotexts:
        at.set_color(DARK_BG)
        at.set_fontweight("bold")
        at.set_fontsize(9)

    ax.set_title("Risk Contribution", fontsize=13, pad=12, fontweight="bold")
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# CHART 3 — Return vs Risk Scatter (SML)
# ─────────────────────────────────────────────

def plot_sml_scatter(
    capm_df:    pd.DataFrame,
    portfolio:  dict,
    rf_annual:  float,
    market_label: str,
) -> plt.Figure:
    """
    Scatter plot of each asset's (beta, actual return) against the
    Security Market Line (SML) from CAPM.

    Assets above the SML → positive alpha (outperforming)
    Assets below the SML → negative alpha (underperforming)
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    _style_figure(fig, ax)

    # ── Security Market Line ──
    beta_range = np.linspace(
        min(-0.2, capm_df["beta"].min() - 0.3),
        max(2.0,  capm_df["beta"].max() + 0.4),
        200
    )
    # Proxy market return from CAPM expected returns
    avg_expected = capm_df["expected_return_pct"].mean()
    avg_beta     = capm_df["beta"].mean()
    mrp          = (avg_expected - rf_annual * 100) / avg_beta if avg_beta != 0 else 6.0
    sml_y        = rf_annual * 100 + beta_range * mrp

    ax.plot(beta_range, sml_y, color=MUTED, linestyle="--",
            linewidth=1.5, label="Security Market Line", zorder=2)

    # ── Individual assets ──
    colors_map = plt.cm.cool(np.linspace(0.2, 0.9, len(capm_df)))
    for i, (ticker, row) in enumerate(capm_df.iterrows()):
        color = colors_map[i]
        ax.scatter(row["beta"], row["actual_return_pct"],
                   s=130, color=color, zorder=5,
                   edgecolors=TEXT, linewidths=0.8)
        ax.annotate(
            ticker,
            (row["beta"], row["actual_return_pct"]),
            textcoords="offset points",
            xytext=(9, 4),
            fontsize=9,
            color=color,
            fontweight="bold",
        )
        # Dashed line from SML to actual point (shows alpha gap)
        sml_at_beta = rf_annual * 100 + row["beta"] * mrp
        ax.plot(
            [row["beta"], row["beta"]],
            [sml_at_beta, row["actual_return_pct"]],
            color=color, linestyle=":", linewidth=0.8, alpha=0.5, zorder=3
        )

    # ── Portfolio point ──
    ax.scatter(
        portfolio["beta"], portfolio["return_pct"],
        s=220, marker="*", color=ACCENT2, zorder=6,
        edgecolors=TEXT, linewidths=0.8, label="Portfolio"
    )
    ax.annotate(
        "Portfolio",
        (portfolio["beta"], portfolio["return_pct"]),
        textcoords="offset points",
        xytext=(10, 5),
        fontsize=9,
        color=ACCENT2,
        fontweight="bold",
    )

    # ── Risk-free rate line ──
    ax.axhline(
        rf_annual * 100,
        color=GREEN, linestyle=":", linewidth=1.0,
        label=f"Risk-Free Rate ({rf_annual*100:.2f}%)", alpha=0.7
    )

    ax.set_xlabel("Beta (β)", fontsize=10)
    ax.set_ylabel("Annualised Return (%)", fontsize=10)
    ax.set_title(
        f"Return vs Risk  ·  Security Market Line ({market_label})",
        fontsize=12, fontweight="bold", pad=12
    )
    ax.legend(fontsize=8, facecolor=CARD_BG, labelcolor=TEXT,
              edgecolor=MUTED, framealpha=0.9)

    # Annotation: above/below SML
    ax.text(0.02, 0.97, "↑ Above SML = positive alpha",
            transform=ax.transAxes, fontsize=7.5,
            color=GREEN, va="top", alpha=0.8)
    ax.text(0.02, 0.92, "↓ Below SML = negative alpha",
            transform=ax.transAxes, fontsize=7.5,
            color=ACCENT2, va="top", alpha=0.8)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# CHART 4 — Beta Bar Chart
# ─────────────────────────────────────────────

def plot_beta_bars(capm_df: pd.DataFrame) -> plt.Figure:
    """
    Horizontal bar chart of asset betas.
    Blue bars  = beta > 1 (aggressive)
    Green bars = beta < 1 (defensive)
    Dashed line at β = 1 (market benchmark)
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    _style_figure(fig, ax)

    tickers = capm_df.index.tolist()
    betas   = capm_df["beta"].values
    colors  = [ACCENT if b >= 1 else GREEN for b in betas]

    bars = ax.bar(
        tickers, betas,
        color=colors,
        edgecolor=DARK_BG,
        linewidth=1.5,
        width=0.55,
        zorder=3,
    )

    # Market line
    ax.axhline(1.0, color=ACCENT2, linestyle="--",
               linewidth=1.5, label="β = 1.0  (Market)", zorder=4)
    ax.axhline(0.0, color=MUTED,   linestyle=":",
               linewidth=0.8, alpha=0.5, zorder=2)

    # Value labels on bars
    for bar, b in zip(bars, betas):
        ypos = b + 0.04 if b >= 0 else b - 0.10
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            ypos,
            f"{b:.2f}",
            ha="center", va="bottom",
            fontsize=9, color=TEXT, fontweight="bold"
        )

    ax.set_title("Asset Beta Distribution", fontsize=12,
                 fontweight="bold", pad=12)
    ax.set_ylabel("Beta (β)", fontsize=10)

    # Legend patches
    aggressive_patch = mpatches.Patch(color=ACCENT, label="β ≥ 1  (Aggressive)")
    defensive_patch  = mpatches.Patch(color=GREEN,  label="β < 1  (Defensive)")
    market_line      = plt.Line2D([0], [0], color=ACCENT2, linestyle="--",
                                  linewidth=1.5, label="β = 1.0  (Market)")
    ax.legend(handles=[aggressive_patch, defensive_patch, market_line],
              fontsize=8, facecolor=CARD_BG, labelcolor=TEXT,
              edgecolor=MUTED, framealpha=0.9)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# CONVENIENCE — render all 4 charts at once
# ─────────────────────────────────────────────

def plot_all(
    returns:      pd.DataFrame,
    capm_df:      pd.DataFrame,
    portfolio:    dict,
    rf_annual:    float,
    market_label: str,
    save_path:    str = None,
) -> dict:
    """
    Generate all 4 charts. Optionally save each to disk.

    Returns dict of {chart_name: matplotlib Figure}
    """
    figures = {
        "correlation":      plot_correlation_heatmap(returns),
        "risk_contribution": plot_risk_contribution(portfolio["risk_contrib"], portfolio["tickers"]),
        "sml_scatter":      plot_sml_scatter(capm_df, portfolio, rf_annual, market_label),
        "beta_bars":        plot_beta_bars(capm_df),
    }

    if save_path:
        for name, fig in figures.items():
            fig.savefig(f"{save_path}/{name}.png", dpi=150,
                        bbox_inches="tight", facecolor=DARK_BG)
            print(f"  Saved: {save_path}/{name}.png")

    return figures


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from data_fetcher        import load_portfolio_data
    from risk_models         import build_capm_table
    from portfolio_analysis  import build_portfolio

    print("Testing visualization.py...\n")

    tickers    = ["AAPL", "MSFT", "NVDA", "KO"]
    quantities = [10, 6, 3, 12]

    data      = load_portfolio_data(tickers, "S&P 500 (US)", period="2y")
    rf        = data["market_config"]["rf"]
    capm_df   = build_capm_table(data["stock_returns"], data["market_returns"], rf)
    portfolio = build_portfolio(tickers, quantities, data["stock_returns"],
                                data["statistics"], capm_df, rf)

    figs = plot_all(
        returns       = data["stock_returns"],
        capm_df       = capm_df,
        portfolio     = portfolio,
        rf_annual     = rf,
        market_label  = data["market_config"]["label"],
        save_path     = ".",   # saves PNGs to current folder
    )

    print(f"\n  ✅ {len(figs)} charts generated and saved.")
    print("  Open correlation.png, risk_contribution.png, sml_scatter.png, beta_bars.png")

    plt.show()