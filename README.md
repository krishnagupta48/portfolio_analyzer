# 📊 Portfolio Analyzer

> A modular portfolio analytics tool built in Python — implements CAPM, OLS beta estimation, Jensen's Alpha, Sharpe ratio, marginal risk contribution, and a rule-based recommendation engine. Supports live S&P 500 and NIFTY 50 market data via an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![yFinance](https://img.shields.io/badge/Data-yFinance-0064A5?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## What it does

You enter a list of stock tickers and your holdings. The tool pulls live market data, runs the full CAPM pipeline on each asset, evaluates the combined portfolio, and behaves like a portfolio analyst — explaining what the numbers mean and what to change.

**Metrics computed:**
- Beta via OLS regression against market index
- CAPM expected return: `E(Ri) = Rf + β(E(Rm) − Rf)`
- Jensen's Alpha: actual return − CAPM benchmark
- Portfolio return, volatility, and Sharpe ratio
- Marginal risk contribution per asset
- Composite portfolio score (0–5) across Sharpe, diversification, alpha, and beta neutrality

**Outputs:**
- Summary metrics dashboard
- Asset-level CAPM table with colour-coded alpha and beta
- Correlation heatmap, risk contribution pie, SML scatter, beta bar chart
- Rule-based recommendations (risk concentration, beta exposure, alpha outliers, diversification gaps)

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/krishnagupta48/portfolio_analyzer.git
cd portfolio_analyzer

# 2. Install dependencies
pip install streamlit yfinance pandas numpy matplotlib seaborn scipy

# 3. Run the dashboard
python -m streamlit run dashboard.py
```

---

## Usage

1. Select **market** — S&P 500 (US) or NIFTY 50 (India)
2. Select **lookback period** — 1 to 5 years
3. Enter **tickers** — one per line
   - US: `AAPL`, `MSFT`, `NVDA`, `KO`
   - India: `RELIANCE`, `INFY`, `TCS` — `.NS` suffix added automatically
4. Enter **quantities** (optional) — for value-weighted analysis
5. Select **risk-free rate** from plain-English dropdown
6. Click **Analyse Portfolio**

---

## Project Structure

```
portfolio_analyzer/
│
├── data_fetcher.py           # yFinance download → log returns → statistics
├── risk_models.py            # CAPM, OLS beta, Jensen's alpha per asset
├── portfolio_analysis.py     # Portfolio return, volatility, Sharpe, risk contribution, scoring
├── recommendation_engine.py  # Rule-based advisor — 6 independent checks
├── visualization.py          # 4 matplotlib/seaborn charts
├── input_module.py           # Input parsing, validation, CLI mode
└── dashboard.py              # Streamlit frontend — wires all modules together
```

Each file has one responsibility and can be tested independently — run any module directly with `python <filename>.py` to verify it works in isolation.

---

## Architecture

```
User Input
    │
    ▼
input_module.py          — parse tickers, quantities, market, period
    │
    ▼
data_fetcher.py          — download prices, compute log returns & covariance matrix
    │
    ▼
risk_models.py           — OLS regression → beta, CAPM expected return, Jensen's alpha
    │
    ▼
portfolio_analysis.py    — weights, portfolio σ, Sharpe, marginal risk contribution, score
    │
    ▼
recommendation_engine.py — rule checks → ranked, actionable suggestions
    │
    ▼
visualization.py         — 4 charts rendered inline
    │
    ▼
dashboard.py             — Streamlit UI presenting all outputs
```

---

## Example Output

| Metric | Value |
|---|---|
| Expected Return | 18.4% |
| Volatility | 22.1% |
| Sharpe Ratio | 0.71 |
| Portfolio Beta | 1.08 → Market Tracking |
| Portfolio Score | 3.6 / 5.0 ⭐⭐⭐✨☆ |

**Sample Recommendation**
> ⚠️ Risk Concentration — NVDA contributes 41.3% of total portfolio risk despite being only 9.7% of holdings. Consider trimming this position or adding uncorrelated assets.

---

## Tech Stack

| Layer | Library |
|---|---|
| Data | yFinance, Pandas |
| Modelling | NumPy, SciPy (OLS regression) |
| Visualisation | Matplotlib, Seaborn |
| Dashboard | Streamlit |

---

## Roadmap

- [ ] Fama-French 3-factor model (upgrade from CAPM)
- [ ] Monte Carlo portfolio simulation + efficient frontier
- [ ] Sector diversification check
- [ ] Export report as PDF

---

## Author

**Krishna Gupta** — Dual Degree (M.Sc. Economics + B.E. Electronics & Instrumentation), BITS Pilani Goa
[LinkedIn](https://linkedin.com/in/krishna-gupta) · [GitHub](https://github.com/krishnagupta48)
