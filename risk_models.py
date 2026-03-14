"""
risk_models.py — File 2 of 7
Portfolio Analyzer | Financial Model Engine

Responsibilities:
  - Compute beta for each asset via OLS regression (Single Index Model)
  - Compute CAPM expected return: E(Ri) = Rf + Bi * (E(Rm) - Rf)
  - Compute Jensen's Alpha: actual return - CAPM expected return
  - Summarise results in a clean DataFrame
"""

import pandas as pd
import numpy as np
from scipy import stats


# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────

def compute_beta(asset_returns: pd.Series, market_returns: pd.Series) -> dict:
    """
    Estimate beta using OLS regression of asset returns on market returns.

    Single Index Model:
        Ri = alpha + beta * Rm + epsilon

    Beta = Cov(Ri, Rm) / Var(Rm)
    This is equivalent to the OLS slope coefficient.

    Parameters
    ----------
    asset_returns  : pd.Series — daily log returns for one asset
    market_returns : pd.Series — daily log returns for the market index

    Returns
    -------
    dict with beta, intercept (daily alpha), r_squared, p_value
    """
    # Align series to common dates
    common = asset_returns.index.intersection(market_returns.index)
    r_i = asset_returns.loc[common].dropna()
    r_m = market_returns.loc[common].dropna()

    common = r_i.index.intersection(r_m.index)
    r_i, r_m = r_i.loc[common], r_m.loc[common]

    slope, intercept, r_value, p_value, std_err = stats.linregress(r_m, r_i)

    return {
        "beta":        round(slope, 4),
        "intercept":   round(intercept, 6),   # daily alpha (Jensen's raw)
        "r_squared":   round(r_value ** 2, 4),
        "p_value":     round(p_value, 4),
        "std_err":     round(std_err, 4),
    }


def compute_capm_expected_return(beta: float, rf_annual: float, market_return_annual: float) -> float:
    """
    CAPM formula:
        E(Ri) = Rf + Beta * (E(Rm) - Rf)

    Parameters
    ----------
    beta                 : float — asset beta
    rf_annual            : float — risk-free rate (annualised, decimal e.g. 0.05)
    market_return_annual : float — expected market return (annualised, decimal)

    Returns
    -------
    float — CAPM expected return (annualised, decimal)
    """
    equity_risk_premium = market_return_annual - rf_annual
    return rf_annual + beta * equity_risk_premium


def compute_jensens_alpha(actual_return: float, capm_return: float) -> float:
    """
    Jensen's Alpha = Actual Return - CAPM Expected Return

    Positive alpha → asset outperformed its risk-adjusted benchmark
    Negative alpha → asset underperformed its risk-adjusted benchmark

    Parameters
    ----------
    actual_return : float — realised annualised return (decimal)
    capm_return   : float — CAPM expected return (decimal)

    Returns
    -------
    float — alpha (annualised, decimal)
    """
    return actual_return - capm_return


# ─────────────────────────────────────────────
# MAIN BUILDER
# ─────────────────────────────────────────────

def build_capm_table(
    stock_returns:  pd.DataFrame,
    market_returns: pd.Series,
    rf_annual:      float,
) -> pd.DataFrame:
    """
    Run the full CAPM pipeline for all assets and return a summary DataFrame.

    Parameters
    ----------
    stock_returns  : pd.DataFrame — daily log returns, one column per ticker
    market_returns : pd.Series    — daily log returns for the market index
    rf_annual      : float        — risk-free rate (annualised, decimal)

    Returns
    -------
    pd.DataFrame with columns:
        beta, r_squared, actual_return_pct, expected_return_pct,
        alpha_pct, equity_risk_premium_pct, p_value
    Index: ticker names
    """
    ann = 252
    market_return_annual = float(market_returns.mean() * ann)

    rows = []
    for ticker in stock_returns.columns:
        r_i = stock_returns[ticker].dropna()

        # 1. Beta via OLS
        beta_stats = compute_beta(r_i, market_returns)
        beta       = beta_stats["beta"]

        # 2. Actual annualised return
        actual_return = float(r_i.mean() * ann)

        # 3. CAPM expected return
        expected_return = compute_capm_expected_return(beta, rf_annual, market_return_annual)

        # 4. Jensen's alpha
        alpha = compute_jensens_alpha(actual_return, expected_return)

        rows.append({
            "ticker":                 ticker,
            "beta":                   round(beta, 3),
            "r_squared":              round(beta_stats["r_squared"], 3),
            "p_value":                round(beta_stats["p_value"], 4),
            "actual_return_pct":      round(actual_return * 100, 2),
            "expected_return_pct":    round(expected_return * 100, 2),
            "alpha_pct":              round(alpha * 100, 2),
            "equity_risk_premium_pct": round((market_return_annual - rf_annual) * 100, 2),
        })

    df = pd.DataFrame(rows).set_index("ticker")
    return df


def interpret_beta(beta: float) -> str:
    """Return a plain-English interpretation of a beta value."""
    if beta < 0:
        return "Inverse market movement"
    elif beta < 0.5:
        return "Highly defensive"
    elif beta < 0.85:
        return "Defensive"
    elif beta < 1.15:
        return "Market tracking"
    elif beta < 1.5:
        return "Moderately aggressive"
    else:
        return "Highly aggressive"


def interpret_alpha(alpha_pct: float) -> str:
    """Return a plain-English interpretation of Jensen's alpha."""
    if alpha_pct > 5:
        return "Strong outperformer"
    elif alpha_pct > 2:
        return "Mild outperformer"
    elif alpha_pct > -2:
        return "In line with CAPM"
    elif alpha_pct > -5:
        return "Mild underperformer"
    else:
        return "Significant underperformer"


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Import File 1 — must be in the same folder
    from data_fetcher import load_portfolio_data

    print("Testing risk_models.py...\n")

    tickers = ["AAPL", "MSFT", "NVDA", "KO"]
    data    = load_portfolio_data(tickers, "S&P 500 (US)", period="2y")

    rf_annual = data["market_config"]["rf"]

    capm_df = build_capm_table(
        stock_returns  = data["stock_returns"],
        market_returns = data["market_returns"],
        rf_annual      = rf_annual,
    )

    print("── CAPM Results ──\n")
    print(capm_df.to_string())

    print("\n── Interpretations ──")
    for ticker, row in capm_df.iterrows():
        print(f"  {ticker:10s}  Beta: {row['beta']:6.3f} → {interpret_beta(row['beta']):25s} | "
              f"Alpha: {row['alpha_pct']:+6.2f}% → {interpret_alpha(row['alpha_pct'])}")