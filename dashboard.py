"""
dashboard.py — File 7 of 7
Portfolio Analyzer | Streamlit Dashboard

Wires together all 6 modules:
    input_module        → parse & validate user inputs
    data_fetcher        → download prices, compute returns & statistics
    risk_models         → CAPM, beta, alpha per asset
    portfolio_analysis  → portfolio-level metrics & scoring
    recommendation_engine → rule-based advisor
    visualization       → 4 charts

Run with:
    streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np

from input_module          import (build_portfolio_input, SUPPORTED_MARKETS,
                                   PERIOD_LABELS, DEFAULT_MARKET, DEFAULT_PERIOD)
from data_fetcher          import load_portfolio_data, MARKET_CONFIG
from risk_models           import build_capm_table, interpret_beta, interpret_alpha
from portfolio_analysis    import build_portfolio, star_rating, interpret_beta as port_interpret_beta
from recommendation_engine import generate_recommendations
from visualization         import (plot_correlation_heatmap, plot_risk_contribution,
                                   plot_sml_scatter, plot_beta_bars)

import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title = "Portfolio Analyzer",
    page_icon  = "📊",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)


# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0A0C12;
    color: #E2E8F0;
}
.metric-card {
    background: linear-gradient(135deg, #141720 0%, #1C2030 100%);
    border: 1px solid #2A2F45;
    border-radius: 14px;
    padding: 18px 22px;
    text-align: center;
}
.metric-label {
    font-size: 10px;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 600;
    margin-bottom: 6px;
}
.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #F1F5F9;
    font-family: 'DM Mono', monospace;
    line-height: 1.1;
}
.metric-sub   { font-size: 11px; color: #475569; margin-top: 4px; }
.metric-positive { color: #34D399 !important; }
.metric-negative { color: #F87171 !important; }

.rec-card {
    background: #141720;
    border-left: 3px solid #00D4FF;
    border-radius: 0 10px 10px 0;
    padding: 14px 18px;
    margin-bottom: 10px;
    font-size: 14px;
    line-height: 1.6;
}
.rec-card.high     { border-left-color: #F87171; }
.rec-card.medium   { border-left-color: #FBBF24; }
.rec-card.positive { border-left-color: #34D399; }
.rec-card.info     { border-left-color: #818CF8; }

.section-title { font-size: 18px; font-weight: 700; color: #F1F5F9; margin-bottom: 2px; }
.section-sub   { font-size: 12px; color: #475569; margin-bottom: 14px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style='padding: 8px 0 20px 0;'>
    <span style='font-size:32px; font-weight:800; color:#F1F5F9;'>📊 Portfolio Analyzer</span><br>
    <span style='font-size:13px; color:#475569;'>CAPM · Beta · Sharpe · Risk Attribution · Recommendations</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    market_choice = st.selectbox("Market", list(MARKET_CONFIG.keys()), index=0)
    period_label  = st.selectbox("Lookback Period", list(PERIOD_LABELS.values()), index=1)
    period        = {v: k for k, v in PERIOD_LABELS.items()}[period_label]

    st.markdown("---")
    st.markdown("### 📋 Portfolio Input")

    if "India" in market_choice or "NIFTY" in market_choice:
        default_tickers = "RELIANCE\nINFY\nHDFCBANK\nTCS"
        default_qty     = "5\n10\n8\n15"
        tip = "Enter base symbol (e.g. RELIANCE). .NS added automatically."
    else:
        default_tickers = "AAPL\nMSFT\nNVDA\nKO"
        default_qty     = "10\n6\n3\n12"
        tip = "One ticker per line. E.g. AAPL, MSFT, NVDA"

    st.caption(tip)
    tickers_raw    = st.text_area("Tickers",    value=default_tickers, height=130)
    st.markdown("#### Holdings (optional)")
    st.caption("Leave blank for equal weight")
    quantities_raw = st.text_area("Quantities", value=default_qty,     height=110)

    st.markdown("#### Risk-Free Rate")
    st.caption("This is the 'safe' return you could get by doing nothing (e.g. a fixed deposit or government bond). Used to measure if your portfolio is worth the risk.")

    RF_OPTIONS = {
        "🏦 Indian FD / Savings (~6.5%)":         0.065,
        "🇮🇳 Indian Govt Bond (~7.0%)":            0.070,
        "🇺🇸 US Treasury Bill (~5.25%)":           0.0525,
        "🇺🇸 US Savings Account (~4.5%)":          0.045,
        "💵 Very Conservative (~3%)":              0.030,
        "⚙️  Let me enter manually":               None,
    }

    rf_choice = st.selectbox("What's your safe alternative?", list(RF_OPTIONS.keys()))

    if RF_OPTIONS[rf_choice] is None:
        rf_manual = st.number_input("Enter rate (%)", value=5.0, step=0.25, format="%.2f")
        rf_input  = rf_manual / 100
    else:
        rf_input = RF_OPTIONS[rf_choice]
        st.caption(f"Using {rf_input*100:.2f}% as risk-free rate")

    st.markdown("---")
    run_btn = st.button("🚀 Analyse Portfolio", use_container_width=True, type="primary")
    st.caption("Built with Python · yFinance · Streamlit")


# ─────────────────────────────────────────────
# IDLE STATE
# ─────────────────────────────────────────────
if not run_btn:
    st.markdown("""
    <div style='text-align:center; padding:80px 40px; color:#334155;'>
        <div style='font-size:56px;'>📈</div>
        <div style='font-size:20px; font-weight:700; margin-top:16px; color:#475569;'>
            Configure your portfolio in the sidebar
        </div>
        <div style='font-size:14px; margin-top:8px;'>
            Enter tickers → set holdings → click Analyse Portfolio
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────
# PARSE INPUTS
# ─────────────────────────────────────────────
portfolio_input, input_errors = build_portfolio_input(
    tickers_raw    = tickers_raw,
    quantities_raw = quantities_raw,
    market         = market_choice,
    period         = period,
    rf_raw         = str(rf_input * 100),
)

if input_errors:
    for e in input_errors:
        st.warning(e)

if portfolio_input is None:
    st.error("❌ Could not parse inputs. Please check your tickers and try again.")
    st.stop()

tickers    = portfolio_input.tickers
quantities = portfolio_input.quantities
rf_annual  = (portfolio_input.rf_override
              if portfolio_input.rf_override is not None
              else MARKET_CONFIG[market_choice]["rf"])


# ─────────────────────────────────────────────
# FETCH & COMPUTE
# ─────────────────────────────────────────────
with st.spinner("⏳ Fetching market data and running models..."):
    try:
        data = load_portfolio_data(tickers, market_choice, period)
    except Exception as e:
        st.error(f"❌ Data fetch failed: {e}")
        st.stop()

tickers = data["valid_tickers"]
if data["invalid_tickers"]:
    st.warning(f"Could not fetch: {data['invalid_tickers']}. Proceeding with: {tickers}")

capm_df   = build_capm_table(data["stock_returns"], data["market_returns"], rf_annual)
portfolio = build_portfolio(tickers, quantities, data["stock_returns"],
                            data["statistics"], capm_df, rf_annual)
recs      = generate_recommendations(portfolio, capm_df)

market_label = data["market_config"]["label"]
date_start   = data["stock_returns"].index[0].strftime("%d %b %Y")
date_end     = data["stock_returns"].index[-1].strftime("%d %b %Y")


# ─────────────────────────────────────────────
# SECTION 1 — SUMMARY METRICS
# ─────────────────────────────────────────────
st.markdown(f"""
<div class='section-title'>Portfolio Summary</div>
<div class='section-sub'>{date_start} → {date_end} · {market_label} · {len(tickers)} assets</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)

ret_color = "metric-positive" if portfolio["return_pct"] > 0 else "metric-negative"
alp_color = "metric-positive" if portfolio["avg_alpha_pct"] > 0 else "metric-negative"

def metric_card(col, label, value, sub="", color_class=""):
    col.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>{label}</div>
        <div class='metric-value {color_class}'>{value}</div>
        <div class='metric-sub'>{sub}</div>
    </div>""", unsafe_allow_html=True)

metric_card(c1, "Expected Return",  f"{portfolio['return_pct']}%",     "Annualised",      ret_color)
metric_card(c2, "Volatility",       f"{portfolio['volatility_pct']}%", "Annualised σ")
metric_card(c3, "Sharpe Ratio",     f"{portfolio['sharpe']}",          "(Rp − Rf) / σp")
metric_card(c4, "Portfolio Beta",   f"{portfolio['beta']}",            port_interpret_beta(portfolio["beta"]))

stars = star_rating(portfolio["score"])
c5.markdown(f"""
<div class='metric-card'>
    <div class='metric-label'>Portfolio Rating</div>
    <div class='metric-value' style='font-size:20px; letter-spacing:3px;'>{stars}</div>
    <div class='metric-sub'>{portfolio['score']} / 5.0</div>
</div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)
metric_card(s1, "Avg Alpha",       f"{portfolio['avg_alpha_pct']}%", "vs CAPM benchmark", alp_color)
metric_card(s2, "Avg Correlation", f"{portfolio['avg_corr']}",       "Diversification proxy")
metric_card(s3, "Risk-Free Rate",  f"{rf_annual*100:.2f}%",          market_label)
metric_card(s4, "Trading Days",    f"{len(data['stock_returns'])}",  f"{period_label} lookback")

st.divider()


# ─────────────────────────────────────────────
# SECTION 2 — ASSET TABLE
# ─────────────────────────────────────────────
st.markdown("<div class='section-title'>Asset-Level CAPM Metrics</div>", unsafe_allow_html=True)
st.markdown("<div class='section-sub'>Beta via OLS regression · Jensen's Alpha = Actual − CAPM Expected Return</div>", unsafe_allow_html=True)

display_df = capm_df.copy()
display_df.columns = ["Beta (β)", "R²", "p-value",
                      "Actual Return (%)", "CAPM Expected (%)",
                      "Alpha (%)", "Equity Risk Premium (%)"]

def colour_alpha(val):
    if val > 2:    return "color: #34D399; font-weight:600"
    elif val < -2: return "color: #F87171; font-weight:600"
    return "color: #94A3B8"

def colour_beta(val):
    if val > 1.3:   return "color: #F87171"
    elif val < 0.5: return "color: #34D399"
    return "color: #94A3B8"

styled = (display_df.style
    .applymap(colour_alpha, subset=["Alpha (%)"])
    .applymap(colour_beta,  subset=["Beta (β)"])
    .format(precision=2))

st.dataframe(styled, use_container_width=True)

st.markdown("<br><div class='section-sub'>Holdings & Risk Attribution</div>", unsafe_allow_html=True)
wt_df = pd.DataFrame({
    "Ticker":                tickers,
    "Weight (%)":            [round(w * 100, 1) for w in portfolio["weights"]],
    "Risk Contribution (%)": [round(r * 100, 1) for r in portfolio["risk_contrib"]],
    "Beta (β)":              [capm_df.loc[t, "beta"] for t in tickers],
    "Alpha (%)":             [capm_df.loc[t, "alpha_pct"] for t in tickers],
    "Interpretation":        [interpret_beta(capm_df.loc[t, "beta"]) for t in tickers],
}).set_index("Ticker")

st.dataframe(wt_df, use_container_width=True)
st.divider()


# ─────────────────────────────────────────────
# SECTION 3 — CHARTS
# ─────────────────────────────────────────────
st.markdown("<div class='section-title'>Visualisations</div>", unsafe_allow_html=True)
st.markdown("<div class='section-sub'>Correlation · Risk Attribution · Security Market Line · Beta Distribution</div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.pyplot(plot_correlation_heatmap(data["stock_returns"]))
    st.pyplot(plot_beta_bars(capm_df))
with col2:
    st.pyplot(plot_risk_contribution(portfolio["risk_contrib"], tickers))
    st.pyplot(plot_sml_scatter(capm_df, portfolio, rf_annual, market_label))

st.divider()


# ─────────────────────────────────────────────
# SECTION 4 — SCORE BREAKDOWN
# ─────────────────────────────────────────────
st.markdown("<div class='section-title'>Score Breakdown</div>", unsafe_allow_html=True)
st.markdown("<div class='section-sub'>Composite 0–5 rating across four weighted dimensions</div>", unsafe_allow_html=True)

score_cols = st.columns(len(portfolio["score_breakdown"]))
for i, (metric, val) in enumerate(portfolio["score_breakdown"].items()):
    bar = "█" * int(val) + "░" * (5 - int(val))
    score_cols[i].markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>{metric}</div>
        <div class='metric-value' style='font-size:22px;'>{val:.2f}</div>
        <div class='metric-sub' style='font-family:monospace; letter-spacing:3px; font-size:14px;'>{bar}</div>
    </div>""", unsafe_allow_html=True)

st.divider()


# ─────────────────────────────────────────────
# SECTION 5 — RECOMMENDATIONS
# ─────────────────────────────────────────────
st.markdown("<div class='section-title'>🧠 Recommendations</div>", unsafe_allow_html=True)
st.markdown("<div class='section-sub'>Rule-based analysis across risk concentration, beta, alpha, and diversification</div>", unsafe_allow_html=True)

severity_class = {"high": "high", "medium": "medium",
                  "positive": "positive", "info": "info", "low": ""}

for rec in recs:
    css = severity_class.get(rec["severity"], "")
    st.markdown(f"""
    <div class='rec-card {css}'>
        <strong>{rec['type']}</strong><br>{rec['msg']}
    </div>""", unsafe_allow_html=True)

st.divider()


# ─────────────────────────────────────────────
# SECTION 6 — RAW DATA EXPLORER
# ─────────────────────────────────────────────
with st.expander("📂 Raw Data Explorer"):
    tab1, tab2, tab3 = st.tabs(["📈 Normalised Price History",
                                 "📋 Daily Returns (last 30d)",
                                 "🔢 Correlation Matrix"])

    with tab1:
        norm = data["stock_prices"] / data["stock_prices"].iloc[0] * 100
        st.line_chart(norm)
        st.caption("All assets rebased to 100 at start of period.")

    with tab2:
        ret_display = (data["stock_returns"].tail(30) * 100).round(3)
        st.dataframe(
            ret_display.style.background_gradient(cmap="RdYlGn", axis=None),
            use_container_width=True
        )
        st.caption("Daily log returns (%). Green = positive, Red = negative.")

    with tab3:
        st.dataframe(
            data["statistics"]["corr_matrix"].style
                .background_gradient(cmap="coolwarm", vmin=-1, vmax=1)
                .format(precision=3),
            use_container_width=True
        )