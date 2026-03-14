"""
portfolio_analysis.py — File 3 of 7
Portfolio Analyzer | Portfolio Analytics Layer

Responsibilities:
  - Compute portfolio weights from quantities (or equal-weight)
  - Compute portfolio return:     Rp = sum(wi * Ri)
  - Compute portfolio volatility: σp = sqrt(w' * Σ * w)
  - Compute portfolio beta:       βp = sum(wi * βi)
  - Compute marginal risk contributions per asset
  - Compute Sharpe ratio
  - Compute average pairwise correlation (diversification proxy)
  - Compute composite portfolio score (0–5)
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# WEIGHTS
# ─────────────────────────────────────────────

def compute_weights(tickers: list, quantities: list = None) -> np.ndarray:
    """
    Convert holdings to portfolio weights.

    If quantities are provided → value-weighted (assumes equal price per unit,
    so weight = quantity / total quantity — good enough for relative sizing).
    If not provided → equal weight.

    Parameters
    ----------
    tickers    : list of ticker strings
    quantities : list of floats (optional)

    Returns
    -------
    np.ndarray of weights summing to 1.0
    """
    n = len(tickers)

    if quantities and len(quantities) == n and sum(quantities) > 0:
        q = np.array(quantities, dtype=float)
        return q / q.sum()
    else:
        return np.ones(n) / n


# ─────────────────────────────────────────────
# PORTFOLIO METRICS
# ─────────────────────────────────────────────

def compute_portfolio_return(weights: np.ndarray, mean_returns_annual: pd.Series) -> float:
    """
    Portfolio expected return.
        Rp = Σ wi * Ri
    Returns annualised return as a decimal.
    """
    return float(np.dot(weights, mean_returns_annual))


def compute_portfolio_volatility(weights: np.ndarray, cov_matrix_annual: pd.DataFrame) -> float:
    """
    Portfolio volatility (standard deviation).
        σp = sqrt(w' * Σ * w)
    Returns annualised volatility as a decimal.
    """
    variance = float(weights @ cov_matrix_annual.values @ weights)
    return float(np.sqrt(max(variance, 0)))


def compute_sharpe_ratio(port_return: float, port_vol: float, rf_annual: float) -> float:
    """
    Sharpe Ratio = (Rp - Rf) / σp
    Higher is better. >1 is good. >2 is excellent.
    """
    if port_vol <= 0:
        return 0.0
    return round((port_return - rf_annual) / port_vol, 4)


def compute_portfolio_beta(weights: np.ndarray, capm_df: pd.DataFrame, tickers: list) -> float:
    """
    Portfolio beta = weighted average of individual betas.
        βp = Σ wi * βi

    Interpretation:
        βp < 0.5  → defensive
        βp ≈ 1.0  → market tracking
        βp > 1.3  → aggressive
    """
    betas = capm_df.loc[tickers, "beta"].values
    return round(float(np.dot(weights, betas)), 4)


def compute_risk_contributions(weights: np.ndarray, cov_matrix_annual: pd.DataFrame) -> np.ndarray:
    """
    Marginal risk contribution of each asset to total portfolio variance.

    Formula:
        RC_i = wi * (Σw)_i / σp²

    Each RC_i sums to 1 across all assets.
    An asset with RC = 0.5 contributes 50% of total portfolio risk
    regardless of its portfolio weight.

    Returns
    -------
    np.ndarray of fractional risk contributions (sums to ~1.0)
    """
    port_var = float(weights @ cov_matrix_annual.values @ weights)

    if port_var <= 0:
        return weights.copy()

    marginal = cov_matrix_annual.values @ weights          # vector: dσp²/dwi
    rc = weights * marginal / port_var                     # fractional contributions
    return rc


def compute_avg_correlation(corr_matrix: pd.DataFrame) -> float:
    """
    Average pairwise correlation across all asset pairs (upper triangle only).
    Used as a diversification proxy — lower is better.

    corr = -1 → perfect negative correlation (max diversification)
    corr = +1 → perfect positive correlation (no diversification benefit)
    """
    n = len(corr_matrix)
    if n < 2:
        return 1.0
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    return round(float(upper.stack().mean()), 4)


# ─────────────────────────────────────────────
# PORTFOLIO SCORE
# ─────────────────────────────────────────────

def compute_portfolio_score(
    sharpe:    float,
    avg_alpha: float,   # in percent e.g. 4.2
    avg_corr:  float,
    port_beta: float,
) -> tuple:
    """
    Composite portfolio score from 0 to 5.

    Weights:
        Sharpe ratio        → 40%  (risk-adjusted return quality)
        Diversification     → 20%  (low correlation is good)
        Average alpha       → 20%  (outperformance vs CAPM)
        Beta neutrality     → 20%  (how close to market-neutral)

    Returns
    -------
    total_score   : float (0–5)
    breakdown     : dict of individual sub-scores
    """
    # Sharpe: 0 → score 0, 2.0 → score 5
    sharpe_score = max(0.0, min(5.0, (sharpe / 2.0) * 5))

    # Diversification: corr=−1 → 5, corr=+1 → 0
    div_score = max(0.0, min(5.0, ((1 - avg_corr) / 2) * 5))

    # Alpha: −5% → 0, +5% → 5 (linear scale)
    alpha_score = max(0.0, min(5.0, ((avg_alpha + 5) / 10) * 5))

    # Beta neutrality: beta=1.0 → 5, penalise deviation
    beta_score = max(0.0, min(5.0, 5 - abs(port_beta - 1.0) * 2))

    total = (0.40 * sharpe_score +
             0.20 * div_score    +
             0.20 * alpha_score  +
             0.20 * beta_score)

    breakdown = {
        "Sharpe (40%)":          round(sharpe_score, 2),
        "Diversification (20%)": round(div_score, 2),
        "Alpha (20%)":           round(alpha_score, 2),
        "Beta Neutrality (20%)": round(beta_score, 2),
    }

    return round(total, 2), breakdown


# ─────────────────────────────────────────────
# MAIN BUILDER
# ─────────────────────────────────────────────

def build_portfolio(
    tickers:      list,
    quantities:   list,
    stock_returns: pd.DataFrame,
    statistics:   dict,
    capm_df:      pd.DataFrame,
    rf_annual:    float,
) -> dict:
    """
    Full portfolio analytics pipeline in one call.

    Parameters
    ----------
    tickers       : list of ticker strings
    quantities    : list of floats (holdings) or empty list for equal weight
    stock_returns : pd.DataFrame from data_fetcher
    statistics    : dict from data_fetcher (mean_returns, cov_matrix, corr_matrix)
    capm_df       : pd.DataFrame from risk_models
    rf_annual     : float — risk-free rate (decimal)

    Returns
    -------
    dict with all portfolio-level metrics
    """
    # 1. Weights
    weights = compute_weights(tickers, quantities)

    # 2. Core metrics
    mean_returns = statistics["mean_returns"][tickers]
    cov_matrix   = statistics["cov_matrix"].loc[tickers, tickers]
    corr_matrix  = statistics["corr_matrix"].loc[tickers, tickers]

    port_return   = compute_portfolio_return(weights, mean_returns)
    port_vol      = compute_portfolio_volatility(weights, cov_matrix)
    sharpe        = compute_sharpe_ratio(port_return, port_vol, rf_annual)
    port_beta     = compute_portfolio_beta(weights, capm_df, tickers)
    risk_contrib  = compute_risk_contributions(weights, cov_matrix)
    avg_corr      = compute_avg_correlation(corr_matrix)

    # 3. Average alpha (weighted)
    alphas    = capm_df.loc[tickers, "alpha_pct"].values
    avg_alpha = float(np.dot(weights, alphas))

    # 4. Score
    score, score_breakdown = compute_portfolio_score(sharpe, avg_alpha, avg_corr, port_beta)

    return {
        "tickers":        tickers,
        "weights":        weights,
        "return_pct":     round(port_return * 100, 2),
        "volatility_pct": round(port_vol    * 100, 2),
        "sharpe":         round(sharpe, 3),
        "beta":           port_beta,
        "avg_corr":       avg_corr,
        "avg_alpha_pct":  round(avg_alpha, 2),
        "risk_contrib":   risk_contrib,
        "score":          score,
        "score_breakdown": score_breakdown,
    }


def interpret_beta(beta: float) -> str:
    if abs(beta) < 0.1:   return "Market Neutral"
    elif beta < 0.5:      return "Highly Defensive"
    elif beta < 0.85:     return "Defensive"
    elif beta < 1.15:     return "Market Tracking"
    elif beta < 1.5:      return "Moderately Aggressive"
    else:                 return "Highly Aggressive"


def star_rating(score: float) -> str:
    full  = int(score)
    half  = 1 if (score - full) >= 0.5 else 0
    empty = 5 - full - half
    return "⭐" * full + ("✨" if half else "") + "☆" * empty


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from data_fetcher import load_portfolio_data
    from risk_models  import build_capm_table

    print("Testing portfolio_analysis.py...\n")

    tickers   = ["AAPL", "MSFT", "NVDA", "KO"]
    quantities = [10, 6, 3, 12]

    data = load_portfolio_data(tickers, "S&P 500 (US)", period="2y")
    rf   = data["market_config"]["rf"]

    capm_df  = build_capm_table(data["stock_returns"], data["market_returns"], rf)
    portfolio = build_portfolio(tickers, quantities, data["stock_returns"], data["statistics"], capm_df, rf)

    print("── Portfolio Metrics ──")
    print(f"  Expected Return  : {portfolio['return_pct']}%")
    print(f"  Volatility       : {portfolio['volatility_pct']}%")
    print(f"  Sharpe Ratio     : {portfolio['sharpe']}")
    print(f"  Portfolio Beta   : {portfolio['beta']}  → {interpret_beta(portfolio['beta'])}")
    print(f"  Avg Correlation  : {portfolio['avg_corr']}")
    print(f"  Avg Alpha        : {portfolio['avg_alpha_pct']}%")
    print(f"  Portfolio Score  : {portfolio['score']} / 5.0  {star_rating(portfolio['score'])}")

    print("\n── Weights & Risk Contribution ──")
    for i, t in enumerate(tickers):
        print(f"  {t:10s}  Weight: {portfolio['weights'][i]*100:5.1f}%   Risk Contrib: {portfolio['risk_contrib'][i]*100:5.1f}%")

    print("\n── Score Breakdown ──")
    for metric, val in portfolio["score_breakdown"].items():
        print(f"  {metric:30s}: {val:.2f} / 5")