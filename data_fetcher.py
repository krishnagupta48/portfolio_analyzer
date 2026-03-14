"""
data_fetcher.py — File 1 of 7
Portfolio Analyzer | Data Engine

Responsibilities:
  - Download historical price data via yfinance
  - Convert prices to log returns
  - Compute core statistical ingredients:
      mean returns, volatility, covariance matrix, correlation matrix
"""

import yfinance as yf
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# MARKET CONFIGURATION
# ─────────────────────────────────────────────
MARKET_CONFIG = {
    "S&P 500 (US)":     {"index": "^GSPC", "rf": 0.0525, "label": "S&P 500"},
    "NIFTY 50 (India)": {"index": "^NSEI",  "rf": 0.0675, "label": "NIFTY 50"},
}


# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────

def fetch_prices(tickers: list, market_index: str, period: str = "2y") -> tuple:
    """
    Download adjusted close prices for tickers and market index.

    Parameters
    ----------
    tickers      : list of ticker strings e.g. ["AAPL", "MSFT"]
    market_index : benchmark index ticker e.g. "^GSPC" or "^NSEI"
    period       : lookback period string e.g. "1y", "2y", "3y", "5y"

    Returns
    -------
    stock_prices  : pd.DataFrame  — daily close prices, one column per ticker
    market_prices : pd.Series     — daily close prices for the index
    """
    all_tickers = list(set(tickers + [market_index]))

    raw = yf.download(all_tickers, period=period, auto_adjust=True, progress=False)["Close"]

    # Handle single-ticker edge case (yfinance returns Series instead of DataFrame)
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=all_tickers[0])

    raw.dropna(how="all", inplace=True)
    raw.ffill(inplace=True)

    market_prices = raw[market_index].dropna()
    stock_prices  = raw[[t for t in tickers if t in raw.columns]].dropna()

    return stock_prices, market_prices


def compute_returns(stock_prices: pd.DataFrame, market_prices: pd.Series) -> tuple:
    """
    Convert price series to daily log returns.
    Log returns are used (vs simple returns) for better statistical properties.

    Returns
    -------
    stock_returns  : pd.DataFrame — daily log returns, aligned to common dates
    market_returns : pd.Series    — daily log returns for the index
    """
    stock_returns  = np.log(stock_prices  / stock_prices.shift(1)).dropna()
    market_returns = np.log(market_prices / market_prices.shift(1)).dropna()

    # Align both to the same dates
    common_idx = stock_returns.index.intersection(market_returns.index)

    return stock_returns.loc[common_idx], market_returns.loc[common_idx]


def compute_statistics(returns: pd.DataFrame) -> dict:
    """
    Compute the core statistical ingredients of portfolio theory.

    Returns a dict with:
      mean_returns : pd.Series   — annualised mean return per asset
      volatility   : pd.Series   — annualised standard deviation per asset
      cov_matrix   : pd.DataFrame — annualised covariance matrix
      corr_matrix  : pd.DataFrame — correlation matrix (not annualised)
    """
    ann = 252  # trading days in a year

    return {
        "mean_returns": returns.mean() * ann,
        "volatility":   returns.std()  * np.sqrt(ann),
        "cov_matrix":   returns.cov()  * ann,
        "corr_matrix":  returns.corr(),
    }


def validate_tickers(tickers: list, stock_prices: pd.DataFrame) -> tuple:
    """
    Check which tickers were successfully fetched.

    Returns
    -------
    valid   : list — tickers with data
    invalid : list — tickers that failed
    """
    valid   = [t for t in tickers if t in stock_prices.columns]
    invalid = [t for t in tickers if t not in stock_prices.columns]
    return valid, invalid


# ─────────────────────────────────────────────
# CONVENIENCE WRAPPER
# ─────────────────────────────────────────────

def load_portfolio_data(tickers: list, market_choice: str, period: str = "2y") -> dict:
    """
    One-call wrapper that runs the full data pipeline.

    Parameters
    ----------
    tickers       : list of ticker strings
    market_choice : key from MARKET_CONFIG e.g. "S&P 500 (US)"
    period        : lookback period string

    Returns
    -------
    dict with keys:
      stock_prices, market_prices,
      stock_returns, market_returns,
      statistics,
      valid_tickers, invalid_tickers,
      market_config
    """
    cfg = MARKET_CONFIG[market_choice]

    # 1. Fetch prices
    stock_prices, market_prices = fetch_prices(tickers, cfg["index"], period)

    # 2. Validate
    valid, invalid = validate_tickers(tickers, stock_prices)
    if len(valid) < 2:
        raise ValueError(f"Need at least 2 valid tickers. Got: {valid}. Failed: {invalid}")

    stock_prices = stock_prices[valid]

    # 3. Compute returns
    stock_returns, market_returns = compute_returns(stock_prices, market_prices)

    # 4. Compute statistics
    stats = compute_statistics(stock_returns)

    return {
        "stock_prices":    stock_prices,
        "market_prices":   market_prices,
        "stock_returns":   stock_returns,
        "market_returns":  market_returns,
        "statistics":      stats,
        "valid_tickers":   valid,
        "invalid_tickers": invalid,
        "market_config":   cfg,
    }


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing data_fetcher.py...\n")

    tickers = ["AAPL", "MSFT", "NVDA", "KO"]
    data = load_portfolio_data(tickers, "S&P 500 (US)", period="2y")

    print(f"✅ Valid tickers   : {data['valid_tickers']}")
    print(f"❌ Invalid tickers : {data['invalid_tickers']}")
    print(f"\n📅 Date range      : {data['stock_returns'].index[0].date()} → {data['stock_returns'].index[-1].date()}")
    print(f"📊 Trading days    : {len(data['stock_returns'])}")

    print("\n── Mean Annual Returns ──")
    print((data["statistics"]["mean_returns"] * 100).round(2).to_string(), "%")

    print("\n── Annual Volatility ──")
    print((data["statistics"]["volatility"] * 100).round(2).to_string(), "%")

    print("\n── Correlation Matrix ──")
    print(data["statistics"]["corr_matrix"].round(3))