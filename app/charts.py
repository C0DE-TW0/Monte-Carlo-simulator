"""
charts.py — Plotly chart builders for the Streamlit UI.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


COLORS = {
    "primary": "#00D4FF",
    "danger": "#FF4B4B",
    "success": "#00C896",
    "neutral": "#94A3B8",
    "bg": "#0F172A",
    "surface": "#1E293B",
}


def fan_chart(
    portfolio_paths: np.ndarray,
    percentiles: list[int] = [5, 25, 50, 75, 95],
    title: str = "Portfolio Simulation — Path Fan Chart",
    n_sample_paths: int = 100,
) -> go.Figure:
    """
    Fan chart showing percentile bands of portfolio paths + sample raw paths.
    """
    n_days = portfolio_paths.shape[1]
    x = np.arange(n_days)

    fig = go.Figure()

    # Sample raw paths (light, behind everything)
    sample_idx = np.random.choice(len(portfolio_paths), n_sample_paths, replace=False)
    for idx in sample_idx:
        fig.add_trace(go.Scatter(
            x=x, y=portfolio_paths[idx],
            mode="lines",
            line=dict(color="rgba(148,163,184,0.08)", width=1),
            showlegend=False,
            hoverinfo="skip",
        ))

    # Percentile bands (filled areas)
    pct_values = {p: np.percentile(portfolio_paths, p, axis=0) for p in percentiles}

    band_pairs = [(5, 95), (25, 75)]
    opacities = [0.15, 0.30]

    for (lo, hi), opacity in zip(band_pairs, opacities):
        fig.add_trace(go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([pct_values[hi], pct_values[lo][::-1]]),
            fill="toself",
            fillcolor=f"rgba(0,212,255,{opacity})",
            line=dict(color="rgba(0,0,0,0)"),
            name=f"P{lo}–P{hi}",
            hoverinfo="skip",
        ))

    # Median line
    fig.add_trace(go.Scatter(
        x=x, y=pct_values[50],
        mode="lines",
        line=dict(color=COLORS["primary"], width=2.5),
        name="Median",
    ))

    # Breakeven line
    fig.add_hline(y=1.0, line_dash="dot", line_color=COLORS["neutral"],
                  annotation_text="Breakeven", annotation_position="bottom right")

    fig.update_layout(
        title=title,
        xaxis_title="Trading Days",
        yaxis_title="Portfolio Value (normalised to 1.0)",
        template="plotly_dark",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["surface"],
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
    )
    return fig


def terminal_distribution(
    final_values: np.ndarray,
    var_95: float,
    var_99: float,
    title: str = "Terminal Portfolio Value Distribution",
) -> go.Figure:
    """Histogram of final portfolio values with VaR lines."""
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=final_values,
        nbinsx=80,
        marker_color=COLORS["primary"],
        opacity=0.75,
        name="Simulated outcomes",
    ))

    for level, color, label in [
        (1 - var_95, COLORS["danger"], "VaR 95%"),
        (1 - var_99, "#FF8C00", "VaR 99%"),
    ]:
        fig.add_vline(
            x=level, line_dash="dash", line_color=color,
            annotation_text=label, annotation_position="top left",
        )

    fig.add_vline(x=1.0, line_dash="dot", line_color=COLORS["neutral"],
                  annotation_text="Breakeven")

    fig.update_layout(
        title=title,
        xaxis_title="Terminal Portfolio Value",
        yaxis_title="Frequency",
        template="plotly_dark",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["surface"],
        bargap=0.05,
    )
    return fig


def correlation_heatmap(
    corr: np.ndarray,
    tickers: list[str],
    title: str = "Asset Correlation Matrix",
) -> go.Figure:
    """Annotated heatmap of the correlation matrix."""
    text = [[f"{corr[i, j]:.2f}" for j in range(len(tickers))]
            for i in range(len(tickers))]

    fig = go.Figure(go.Heatmap(
        z=corr,
        x=tickers,
        y=tickers,
        text=text,
        texttemplate="%{text}",
        colorscale="RdBu",
        zmid=0,
        zmin=-1, zmax=1,
        showscale=True,
    ))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["surface"],
    )
    return fig


def asset_path_chart(
    asset_paths: np.ndarray,
    tickers: list[str],
    title: str = "Individual Asset Median Paths",
) -> go.Figure:
    """Median price path per asset, normalised to 1.0."""
    n_days = asset_paths.shape[1]
    x = np.arange(n_days)
    colors = px.colors.qualitative.Set2

    fig = go.Figure()
    for i, ticker in enumerate(tickers):
        median_path = np.median(asset_paths[:, :, i], axis=0)
        normalised = median_path / median_path[0]
        fig.add_trace(go.Scatter(
            x=x, y=normalised,
            mode="lines",
            name=ticker,
            line=dict(color=colors[i % len(colors)], width=2),
        ))

    fig.add_hline(y=1.0, line_dash="dot", line_color=COLORS["neutral"])
    fig.update_layout(
        title=title,
        xaxis_title="Trading Days",
        yaxis_title="Normalised Price",
        template="plotly_dark",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["surface"],
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig
