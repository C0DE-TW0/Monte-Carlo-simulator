"""
portfolio.py — Portfolio construction, weight schemes, and validation.
"""

import numpy as np
import pandas as pd


def equal_weights(n_assets: int) -> np.ndarray:
    return np.ones(n_assets) / n_assets


def custom_weights(weights: list[float]) -> np.ndarray:
    w = np.array(weights, dtype=float)
    if not np.isclose(w.sum(), 1.0):
        w = w / w.sum()  # auto-normalise
    return w


def market_cap_weights(market_caps: dict[str, float]) -> np.ndarray:
    caps = np.array(list(market_caps.values()), dtype=float)
    return caps / caps.sum()


def validate_weights(weights: np.ndarray, tickers: list[str]) -> list[str]:
    """Return list of validation error strings (empty if valid)."""
    errors = []
    if len(weights) != len(tickers):
        errors.append(f"Expected {len(tickers)} weights, got {len(weights)}")
    if np.any(weights < 0):
        errors.append("Weights cannot be negative (long-only portfolio)")
    if not np.isclose(weights.sum(), 1.0, atol=1e-3):
        errors.append(f"Weights sum to {weights.sum():.4f}, must sum to 1.0")
    return errors


def portfolio_summary(
    tickers: list[str],
    weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    corr: np.ndarray,
) -> pd.DataFrame:
    """
    Return a summary DataFrame of portfolio composition and
    per-asset risk/return characteristics.
    """
    cov = np.diag(sigma) @ corr @ np.diag(sigma)
    port_variance = weights @ cov @ weights
    port_vol = np.sqrt(port_variance)
    port_return = weights @ mu

    rows = []
    for i, ticker in enumerate(tickers):
        rows.append({
            "Ticker": ticker,
            "Weight": f"{weights[i]:.1%}",
            "Ann. Drift (μ)": f"{mu[i]:.2%}",
            "Ann. Volatility (σ)": f"{sigma[i]:.2%}",
        })

    summary = pd.DataFrame(rows)
    return summary, port_return, port_vol
