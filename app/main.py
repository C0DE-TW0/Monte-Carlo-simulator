"""
main.py — Streamlit application entry point.

Run with:  streamlit run app/main.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import streamlit as st
import pandas as pd

from core.data import load_market_data
from core.engine import run_simulation
from core.metrics import compute_all_metrics, value_at_risk, conditional_var
from portfolio.portfolio import (
    equal_weights, custom_weights, validate_weights, portfolio_summary
)
from app.charts import (
    fan_chart, terminal_distribution, correlation_heatmap, asset_path_chart
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MC Portfolio Risk Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: #1E293B;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 6px 0;
    }
    .metric-label { color: #94A3B8; font-size: 13px; }
    .metric-value { color: #F8FAFC; font-size: 22px; font-weight: 700; }
    .risk-value   { color: #FF4B4B; }
    .good-value   { color: #00C896; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar — Inputs ─────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Simulation Config")

    st.subheader("Portfolio")
    ticker_input = st.text_input(
        "Tickers (comma-separated)",
        value="AAPL, MSFT, GOOGL, JPM",
        help="Yahoo Finance ticker symbols"
    )
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

    weight_scheme = st.radio(
        "Weight Scheme",
        ["Equal Weight", "Custom Weights"],
        horizontal=True,
    )

    weights = None
    if weight_scheme == "Custom Weights":
        st.markdown("Enter weights (must sum to 1):")
        raw_weights = []
        cols = st.columns(len(tickers))
        for i, (col, ticker) in enumerate(zip(cols, tickers)):
            w = col.number_input(ticker, min_value=0.0, max_value=1.0,
                                 value=round(1 / len(tickers), 2), step=0.05)
            raw_weights.append(w)
        weights = custom_weights(raw_weights)

    st.subheader("Simulation")
    n_paths = st.select_slider(
        "Number of Paths",
        options=[1_000, 2_000, 5_000, 10_000, 20_000],
        value=10_000,
    )
    n_days = st.slider("Horizon (Trading Days)", 21, 504, 252, step=21,
                        help="252 ≈ 1 year")
    model = st.radio("Model", ["GBM", "Jump-Diffusion"], horizontal=True)

    if model == "Jump-Diffusion":
        with st.expander("Jump Parameters"):
            lam = st.slider("Jump Intensity (λ, per year)", 1, 20, 5)
            mu_j = st.slider("Mean Jump Size (μⱼ)", -0.30, 0.10, -0.05, step=0.01)
            sigma_j = st.slider("Jump Vol (σⱼ)", 0.01, 0.30, 0.08, step=0.01)
        jump_params = {"lam": lam, "mu_j": mu_j, "sigma_j": sigma_j}
    else:
        jump_params = None

    st.subheader("Risk Parameters")
    confidence = st.select_slider(
        "VaR/CVaR Confidence",
        options=[0.90, 0.95, 0.99],
        value=0.95,
    )
    risk_free = st.slider("Risk-Free Rate", 0.0, 0.10, 0.05, step=0.005,
                           format="%.1f%%")

    data_period = st.selectbox(
        "Historical Data Period",
        ["1y", "2y", "3y", "5y"],
        index=1,
    )

    run_btn = st.button("▶ Run Simulation", type="primary", use_container_width=True)


# ── Main Panel ────────────────────────────────────────────────────────────────
st.title("📈 Monte Carlo Portfolio Risk Simulator")
st.caption(
    "Geometric Brownian Motion & Merton Jump-Diffusion | "
    "Cholesky-correlated multi-asset simulation | "
    f"{n_paths:,} paths · {n_days}d horizon"
)

if not run_btn:
    st.info("Configure your portfolio in the sidebar and press **▶ Run Simulation**.")
    st.stop()

# ── Data Loading ──────────────────────────────────────────────────────────────
with st.spinner("Fetching market data…"):
    try:
        data = load_market_data(tickers, period=data_period)
    except Exception as e:
        st.error(f"Failed to load market data: {e}")
        st.stop()

if weights is None:
    weights = equal_weights(len(tickers))

errors = validate_weights(weights, tickers)
if errors:
    for err in errors:
        st.error(err)
    st.stop()

# ── Run Simulation ────────────────────────────────────────────────────────────
with st.spinner(f"Running {n_paths:,} Monte Carlo paths…"):
    results = run_simulation(
        last_prices=data["last_prices"],
        weights=weights,
        mu=data["mu"],
        sigma=data["sigma"],
        corr=data["corr"],
        n_paths=n_paths,
        n_days=n_days,
        model=model.lower().replace("-", "_").replace("__", "_"),
        jump_params=jump_params,
    )

metrics = compute_all_metrics(
    results["portfolio_paths"],
    confidence_levels=[0.95, 0.99],
    risk_free_rate=risk_free,
)
final_values = results["portfolio_paths"][:, -1]

# ── Portfolio Summary ─────────────────────────────────────────────────────────
summary_df, port_return, port_vol = portfolio_summary(
    tickers, weights, data["mu"], data["sigma"], data["corr"]
)

st.subheader("Portfolio Composition")
st.dataframe(summary_df, use_container_width=True, hide_index=True)
col1, col2 = st.columns(2)
col1.metric("Portfolio Expected Return (ann.)", f"{port_return:.2%}")
col2.metric("Portfolio Volatility (ann.)", f"{port_vol:.2%}")

st.divider()

# ── Risk Metrics Dashboard ────────────────────────────────────────────────────
st.subheader("📊 Risk Metrics")
display_keys = [k for k in metrics if not k.startswith("_")]
cols = st.columns(len(display_keys))
for col, key in zip(cols, display_keys):
    col.metric(key, metrics[key])

st.divider()

# ── Charts ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📉 Path Fan Chart",
    "📊 Terminal Distribution",
    "🔗 Correlation",
    "📈 Asset Paths",
])

with tab1:
    st.plotly_chart(
        fan_chart(results["portfolio_paths"]),
        use_container_width=True,
    )

with tab2:
    var95 = value_at_risk(final_values, 0.95)
    var99 = value_at_risk(final_values, 0.99)
    st.plotly_chart(
        terminal_distribution(final_values, var95, var99),
        use_container_width=True,
    )

with tab3:
    st.plotly_chart(
        correlation_heatmap(data["corr"], tickers),
        use_container_width=True,
    )

with tab4:
    st.plotly_chart(
        asset_path_chart(results["asset_paths"], tickers),
        use_container_width=True,
    )
