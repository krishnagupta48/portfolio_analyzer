"""
recommendation_engine.py — File 4 of 7
Portfolio Analyzer | Recommendation Engine

Responsibilities:
  - Analyse portfolio metrics from Files 1–3
  - Generate specific, actionable recommendations
  - Flag risk concentrations, beta issues, alpha outliers, diversification gaps
  - Highlight outperformers worth increasing conviction on
  - Return structured list of recommendations with type + message
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# THRESHOLDS — tweak these to adjust sensitivity
# ─────────────────────────────────────────────
THRESHOLDS = {
    "risk_concentration":  0.40,   # flag if one asset > 40% of total risk
    "high_beta":           1.30,   # flag if portfolio beta > 1.3
    "low_beta":            0.50,   # flag if portfolio beta < 0.5
    "low_sharpe":          0.50,   # flag if Sharpe < 0.5
    "high_correlation":    0.70,   # flag if avg pairwise corr > 0.7
    "strong_neg_alpha":   -3.00,   # flag underperformers below this %
    "strong_pos_alpha":    5.00,   # flag outperformers above this %
    "low_r_squared":       0.10,   # flag betas that are unreliable
}


# ─────────────────────────────────────────────
# INDIVIDUAL RULE FUNCTIONS
# ─────────────────────────────────────────────

def check_risk_concentration(portfolio: dict) -> list:
    """Flag any asset contributing disproportionate portfolio risk."""
    recs = []
    tickers      = portfolio["tickers"]
    risk_contrib = portfolio["risk_contrib"]
    weights      = portfolio["weights"]

    for i, ticker in enumerate(tickers):
        rc  = risk_contrib[i]
        wt  = weights[i]
        if rc > THRESHOLDS["risk_concentration"]:
            recs.append({
                "type":     "⚠️  Risk Concentration",
                "severity": "high",
                "ticker":   ticker,
                "msg": (
                    f"**{ticker}** contributes **{rc*100:.1f}%** of total portfolio risk "
                    f"despite being only **{wt*100:.1f}%** of holdings. "
                    f"Consider trimming this position or adding uncorrelated assets to dilute its risk impact."
                )
            })
    return recs


def check_portfolio_beta(portfolio: dict) -> list:
    """Flag portfolios with extreme market exposure."""
    recs  = []
    beta  = portfolio["beta"]

    if beta > THRESHOLDS["high_beta"]:
        recs.append({
            "type":     "📈 High Market Exposure",
            "severity": "medium",
            "ticker":   None,
            "msg": (
                f"Portfolio beta of **{beta}** means your portfolio moves roughly "
                f"**{beta:.1f}×** for every 1% market move. "
                f"In a 10% market drawdown, expect ~{beta*10:.0f}% portfolio decline. "
                f"Consider adding low-beta defensives (utilities, FMCG, bonds) to reduce directional risk."
            )
        })

    elif beta < THRESHOLDS["low_beta"]:
        recs.append({
            "type":     "🛡️  Highly Defensive",
            "severity": "low",
            "ticker":   None,
            "msg": (
                f"Portfolio beta of **{beta}** is very low — you are significantly insulated from market moves. "
                f"If your investment horizon is long-term, consider adding growth assets to capture market upside."
            )
        })

    return recs


def check_sharpe_ratio(portfolio: dict, capm_df: pd.DataFrame) -> list:
    """Flag low risk-adjusted returns and identify the drag."""
    recs   = []
    sharpe = portfolio["sharpe"]

    if sharpe < THRESHOLDS["low_sharpe"]:
        # Identify worst alpha contributor
        worst_ticker = capm_df["alpha_pct"].idxmin()
        worst_alpha  = capm_df.loc[worst_ticker, "alpha_pct"]

        recs.append({
            "type":     "📉 Low Risk-Adjusted Return",
            "severity": "high",
            "ticker":   worst_ticker,
            "msg": (
                f"Sharpe ratio of **{sharpe}** is below the 0.5 threshold — "
                f"you are not being adequately compensated for the risk taken. "
                f"**{worst_ticker}** has the weakest alpha at **{worst_alpha:.2f}%**. "
                f"Evaluate replacing it with a higher alpha or lower volatility alternative."
            )
        })

    return recs


def check_diversification(portfolio: dict) -> list:
    """Flag portfolios where assets are too correlated."""
    recs     = []
    avg_corr = portfolio["avg_corr"]

    if avg_corr > THRESHOLDS["high_correlation"]:
        recs.append({
            "type":     "🔗 Poor Diversification",
            "severity": "medium",
            "ticker":   None,
            "msg": (
                f"Average pairwise correlation of **{avg_corr}** is high — your assets move together. "
                f"The portfolio is behaving like a concentrated sector bet rather than a diversified portfolio. "
                f"Add cross-sector exposure (e.g. commodities, international equities, bonds) to lower correlation."
            )
        })

    return recs


def check_alpha_outliers(capm_df: pd.DataFrame, portfolio: dict) -> list:
    """Flag significant underperformers and outperformers."""
    recs    = []
    tickers = portfolio["tickers"]
    weights = portfolio["weights"]

    for ticker in tickers:
        alpha = capm_df.loc[ticker, "alpha_pct"]
        beta  = capm_df.loc[ticker, "beta"]
        wt    = weights[tickers.index(ticker)]

        # Underperformers
        if alpha < THRESHOLDS["strong_neg_alpha"]:
            recs.append({
                "type":     "📉 Underperformer",
                "severity": "medium",
                "ticker":   ticker,
                "msg": (
                    f"**{ticker}** has alpha of **{alpha:.2f}%** — significantly underperforming "
                    f"its CAPM-implied return given beta of {beta:.2f}. "
                    f"Review the fundamental thesis. If conviction is low, consider replacing it."
                )
            })

        # Outperformers
        elif alpha > THRESHOLDS["strong_pos_alpha"]:
            recs.append({
                "type":     "⭐ Outperformer",
                "severity": "positive",
                "ticker":   ticker,
                "msg": (
                    f"**{ticker}** has alpha of **+{alpha:.2f}%** — generating strong excess return "
                    f"above its CAPM benchmark. Current weight: {wt*100:.1f}%. "
                    f"If conviction remains high, consider whether this weight matches your thesis."
                )
            })

    return recs


def check_beta_reliability(capm_df: pd.DataFrame, portfolio: dict) -> list:
    """Flag betas with low R² — statistically unreliable estimates."""
    recs    = []
    tickers = portfolio["tickers"]

    for ticker in tickers:
        r2 = capm_df.loc[ticker, "r_squared"]
        if r2 < THRESHOLDS["low_r_squared"]:
            recs.append({
                "type":     "ℹ️  Low Beta Reliability",
                "severity": "info",
                "ticker":   ticker,
                "msg": (
                    f"**{ticker}** has R² of **{r2:.3f}** — its beta estimate is statistically weak. "
                    f"Market movements explain very little of this asset's return variance. "
                    f"Treat its beta and CAPM expected return with caution."
                )
            })

    return recs


def check_overall_health(portfolio: dict) -> list:
    """If no major issues found, confirm portfolio looks healthy."""
    return [{
        "type":     "✅ Well-Balanced Portfolio",
        "severity": "positive",
        "ticker":   None,
        "msg": (
            f"No major issues detected. Portfolio score: **{portfolio['score']} / 5.0**. "
            f"Sharpe of {portfolio['sharpe']}, beta of {portfolio['beta']}, "
            f"avg alpha of {portfolio['avg_alpha_pct']:.2f}% — metrics are within healthy ranges."
        )
    }]


# ─────────────────────────────────────────────
# MAIN ENGINE
# ─────────────────────────────────────────────

def generate_recommendations(portfolio: dict, capm_df: pd.DataFrame) -> list:
    """
    Run all rule checks and return a consolidated list of recommendations.

    Parameters
    ----------
    portfolio : dict — output of build_portfolio() from portfolio_analysis.py
    capm_df   : pd.DataFrame — output of build_capm_table() from risk_models.py

    Returns
    -------
    list of dicts, each with keys: type, severity, ticker, msg
    Severity levels: high | medium | low | info | positive
    """
    all_recs = []

    all_recs += check_risk_concentration(portfolio)
    all_recs += check_portfolio_beta(portfolio)
    all_recs += check_sharpe_ratio(portfolio, capm_df)
    all_recs += check_diversification(portfolio)
    all_recs += check_alpha_outliers(capm_df, portfolio)
    all_recs += check_beta_reliability(capm_df, portfolio)

    # Only show "all clear" if no high/medium severity issues
    critical = [r for r in all_recs if r["severity"] in ("high", "medium")]
    if not critical:
        all_recs += check_overall_health(portfolio)

    # Sort: high → medium → low → info → positive
    order = {"high": 0, "medium": 1, "low": 2, "info": 3, "positive": 4}
    all_recs.sort(key=lambda r: order.get(r["severity"], 5))

    return all_recs


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from data_fetcher       import load_portfolio_data
    from risk_models        import build_capm_table
    from portfolio_analysis import build_portfolio

    print("Testing recommendation_engine.py...\n")

    tickers    = ["AAPL", "MSFT", "NVDA", "KO"]
    quantities = [10, 6, 3, 12]

    data      = load_portfolio_data(tickers, "S&P 500 (US)", period="2y")
    rf        = data["market_config"]["rf"]
    capm_df   = build_capm_table(data["stock_returns"], data["market_returns"], rf)
    portfolio = build_portfolio(tickers, quantities, data["stock_returns"], data["statistics"], capm_df, rf)

    recs = generate_recommendations(portfolio, capm_df)

    print(f"  {len(recs)} recommendation(s) generated:\n")
    for i, rec in enumerate(recs, 1):
        # Strip markdown bold markers for clean terminal output
        clean_msg = rec["msg"].replace("**", "")
        print(f"  [{i}] {rec['type']}")
        print(f"      {clean_msg}")
        print()