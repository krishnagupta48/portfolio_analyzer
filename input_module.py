"""
input_module.py — File 6 of 7
Portfolio Analyzer | Input Interface

Responsibilities:
  - Accept and validate user inputs (tickers, quantities, market, period)
  - Normalise ticker formats (uppercase, .NS suffix for Indian stocks)
  - Set sensible defaults where inputs are missing
  - Package everything into a clean PortfolioInput object
  - Provide an interactive CLI mode for terminal use
"""

import re
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
SUPPORTED_MARKETS = {
    "1": "S&P 500 (US)",
    "2": "NIFTY 50 (India)",
}

SUPPORTED_PERIODS = {
    "1": "1y",
    "2": "2y",
    "3": "3y",
    "4": "5y",
}

PERIOD_LABELS = {
    "1y": "1 Year",
    "2y": "2 Years",
    "3y": "3 Years",
    "5y": "5 Years",
}

DEFAULT_MARKET = "S&P 500 (US)"
DEFAULT_PERIOD = "2y"

# Rough validation — tickers are 1–5 uppercase letters, optionally .NS/.BO suffix
TICKER_PATTERN = re.compile(r"^[A-Z0-9]{1,20}(\.[A-Z]{1,2})?$")


# ─────────────────────────────────────────────
# DATA CLASS
# ─────────────────────────────────────────────
@dataclass
class PortfolioInput:
    """
    Structured container for all user-provided portfolio inputs.
    Passed downstream to data_fetcher and all subsequent modules.
    """
    tickers:    list                    # e.g. ["AAPL", "MSFT", "NVDA"]
    quantities: list                    # e.g. [10, 6, 3]  or [] for equal weight
    market:     str                     # e.g. "S&P 500 (US)"
    period:     str                     # e.g. "2y"
    rf_override: Optional[float] = None # user-supplied risk-free rate (decimal) or None

    def summary(self) -> str:
        lines = [
            "── Portfolio Input Summary ──",
            f"  Market        : {self.market}",
            f"  Lookback      : {PERIOD_LABELS.get(self.period, self.period)}",
            f"  Tickers       : {', '.join(self.tickers)}",
        ]
        if self.quantities:
            for t, q in zip(self.tickers, self.quantities):
                lines.append(f"    {t:12s} → {int(q)} shares")
        else:
            lines.append("  Weights       : Equal weight")
        if self.rf_override is not None:
            lines.append(f"  Risk-Free Rate: {self.rf_override*100:.2f}% (user override)")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# VALIDATION HELPERS
# ─────────────────────────────────────────────

def normalise_ticker(raw: str, market: str) -> str:
    """
    Clean and normalise a ticker string.
    - Strip whitespace, convert to uppercase
    - For Indian market: append .NS if no suffix present
    """
    ticker = raw.strip().upper()

    if "NIFTY" in market or "India" in market:
        # Already has exchange suffix → leave it
        if "." not in ticker:
            ticker = ticker + ".NS"

    return ticker


def validate_ticker(ticker: str) -> bool:
    """Basic format check. True if ticker looks valid."""
    return bool(TICKER_PATTERN.match(ticker))


def parse_tickers(raw_input: str, market: str) -> tuple:
    """
    Parse a string of tickers (comma or newline separated).

    Returns
    -------
    valid   : list of clean ticker strings
    invalid : list of strings that failed validation
    """
    # Split on comma, newline, space, or semicolon
    parts = re.split(r"[,\n\s;]+", raw_input.strip())
    parts = [p.strip() for p in parts if p.strip()]

    valid, invalid = [], []
    for p in parts:
        t = normalise_ticker(p, market)
        if validate_ticker(t):
            valid.append(t)
        else:
            invalid.append(p)

    # Deduplicate while preserving order
    seen, deduped = set(), []
    for t in valid:
        if t not in seen:
            seen.add(t)
            deduped.append(t)

    return deduped, invalid


def parse_quantities(raw_input: str, n_tickers: int) -> tuple:
    """
    Parse a string of quantities (comma or newline separated).

    Returns
    -------
    quantities : list of floats (empty list if parsing fails or input is blank)
    error      : str or None
    """
    if not raw_input.strip():
        return [], None   # blank → equal weight, no error

    parts = re.split(r"[,\n\s;]+", raw_input.strip())
    parts = [p.strip() for p in parts if p.strip()]

    try:
        quantities = [float(p) for p in parts]
    except ValueError:
        return [], "Quantities must be numbers. Falling back to equal weight."

    if len(quantities) != n_tickers:
        return [], (
            f"Got {len(quantities)} quantities for {n_tickers} tickers. "
            f"Falling back to equal weight."
        )

    if any(q < 0 for q in quantities):
        return [], "Quantities cannot be negative. Falling back to equal weight."

    if sum(quantities) == 0:
        return [], "Quantities sum to zero. Falling back to equal weight."

    return quantities, None


def parse_rf_rate(raw_input: str) -> tuple:
    """
    Parse optional risk-free rate override.

    Returns
    -------
    rf    : float (decimal) or None
    error : str or None
    """
    if not raw_input.strip():
        return None, None

    try:
        val = float(raw_input.strip().replace("%", ""))
        if val > 1:          # user entered e.g. "5.25" meaning 5.25%
            val = val / 100
        if not (0 <= val <= 0.30):
            return None, "Risk-free rate should be between 0% and 30%. Using market default."
        return val, None
    except ValueError:
        return None, "Invalid risk-free rate. Using market default."


# ─────────────────────────────────────────────
# MAIN BUILDER
# ─────────────────────────────────────────────

def build_portfolio_input(
    tickers_raw:    str,
    quantities_raw: str  = "",
    market:         str  = DEFAULT_MARKET,
    period:         str  = DEFAULT_PERIOD,
    rf_raw:         str  = "",
) -> tuple:
    """
    Parse and validate all raw user inputs into a PortfolioInput object.

    Parameters
    ----------
    tickers_raw    : raw string of tickers (comma/newline separated)
    quantities_raw : raw string of quantities (optional)
    market         : market choice string
    period         : period string e.g. "2y"
    rf_raw         : optional risk-free rate override string

    Returns
    -------
    portfolio_input : PortfolioInput or None (if validation fails)
    errors          : list of error/warning strings
    """
    errors = []

    # 1. Tickers
    tickers, bad_tickers = parse_tickers(tickers_raw, market)
    if bad_tickers:
        errors.append(f"Skipped unrecognised tickers: {bad_tickers}")
    if len(tickers) < 2:
        errors.append(f"Need at least 2 valid tickers. Got: {tickers}")
        return None, errors

    # 2. Quantities
    quantities, qty_err = parse_quantities(quantities_raw, len(tickers))
    if qty_err:
        errors.append(qty_err)

    # 3. Market
    if market not in SUPPORTED_MARKETS.values():
        errors.append(f"Unknown market '{market}'. Using default: {DEFAULT_MARKET}")
        market = DEFAULT_MARKET

    # 4. Period
    if period not in SUPPORTED_PERIODS.values():
        errors.append(f"Unknown period '{period}'. Using default: {DEFAULT_PERIOD}")
        period = DEFAULT_PERIOD

    # 5. Risk-free rate
    rf, rf_err = parse_rf_rate(rf_raw)
    if rf_err:
        errors.append(rf_err)

    portfolio_input = PortfolioInput(
        tickers    = tickers,
        quantities = quantities,
        market     = market,
        period     = period,
        rf_override = rf,
    )

    return portfolio_input, errors


# ─────────────────────────────────────────────
# INTERACTIVE CLI
# ─────────────────────────────────────────────

def run_cli() -> PortfolioInput:
    """
    Interactive command-line input flow.
    Guides the user step by step and returns a validated PortfolioInput.
    """
    print("\n" + "═" * 50)
    print("   📊  Portfolio Analyzer  —  Input Setup")
    print("═" * 50)

    # Market
    print("\n  Select market:")
    for k, v in SUPPORTED_MARKETS.items():
        print(f"    [{k}] {v}")
    market_key = input("  Choice (default 1): ").strip() or "1"
    market = SUPPORTED_MARKETS.get(market_key, DEFAULT_MARKET)
    print(f"  ✓ Market: {market}")

    # Period
    print("\n  Select lookback period:")
    for k, v in SUPPORTED_PERIODS.items():
        print(f"    [{k}] {PERIOD_LABELS[v]}")
    period_key = input("  Choice (default 2): ").strip() or "2"
    period = SUPPORTED_PERIODS.get(period_key, DEFAULT_PERIOD)
    print(f"  ✓ Period: {PERIOD_LABELS[period]}")

    # Tickers
    print("\n  Enter tickers (comma or newline separated).")
    if "India" in market or "NIFTY" in market:
        print("  Tip: Enter base symbol (e.g. RELIANCE) — .NS will be added automatically.")
    else:
        print("  Example: AAPL, MSFT, NVDA, KO")
    tickers_raw = input("  Tickers: ").strip()

    # Quantities
    print("\n  Enter quantities held (optional — press Enter for equal weight).")
    print("  Example: 10, 6, 3, 12")
    quantities_raw = input("  Quantities: ").strip()

    # Risk-free rate
    print("\n  Risk-free rate override (optional — press Enter for market default).")
    rf_raw = input("  Rate (%): ").strip()

    # Build and validate
    portfolio_input, errors = build_portfolio_input(
        tickers_raw    = tickers_raw,
        quantities_raw = quantities_raw,
        market         = market,
        period         = period,
        rf_raw         = rf_raw,
    )

    # Show warnings
    if errors:
        print("\n  ⚠️  Warnings:")
        for e in errors:
            print(f"    • {e}")

    if portfolio_input is None:
        print("\n  ❌ Input validation failed. Please try again.")
        return run_cli()

    print("\n" + portfolio_input.summary())
    print("═" * 50 + "\n")

    return portfolio_input


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing input_module.py — programmatic mode\n")

    # Test 1: clean US input
    pi, errs = build_portfolio_input(
        tickers_raw    = "AAPL, MSFT, NVDA, KO",
        quantities_raw = "10, 6, 3, 12",
        market         = "S&P 500 (US)",
        period         = "2y",
        rf_raw         = "",
    )
    print(pi.summary())
    print(f"  Errors: {errs}\n")

    # Test 2: Indian market — auto .NS suffix
    pi2, errs2 = build_portfolio_input(
        tickers_raw    = "RELIANCE, INFY, TCS, HDFCBANK",
        quantities_raw = "5, 10, 8, 15",
        market         = "NIFTY 50 (India)",
        period         = "2y",
    )
    print(pi2.summary())
    print(f"  Errors: {errs2}\n")

    # Test 3: bad quantities — should fall back to equal weight
    pi3, errs3 = build_portfolio_input(
        tickers_raw    = "AAPL, MSFT, NVDA",
        quantities_raw = "10, 6",            # wrong count
        market         = "S&P 500 (US)",
        period         = "1y",
    )
    print(pi3.summary())
    print(f"  Errors/Warnings: {errs3}\n")

    # Test 4: interactive CLI
    print("─" * 50)
    print("Launching interactive CLI mode...")
    print("(Type your inputs below)\n")
    pi4 = run_cli()
    print("Final input object:")
    print(pi4.summary())
