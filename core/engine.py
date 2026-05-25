"""
engine.py — Monte Carlo simulation engine.

Responsibilities
----------------
1. Generate correlated standard normals via Cholesky decomposition
2. Dispatch to the chosen model (GBM or Jump-Diffusion)
3. Aggregate per-asset paths into portfolio value paths using weights
4. Return both asset-level and portfolio-level results

The Cholesky decomposition is the mathematical core of the engine:
    If L = chol(Σ), then Z_corr = Z_indep @ L.T
    gives correlated normals with the desired covariance structure.
"""

import numpy as np
from core.models import (
    GBMParams,
    JumpDiffusionParams,
    simulate_gbm,
    simulate_jump_diffusion,
)


def _cholesky_normals(
    corr: np.ndarray,
    n_paths: int,
    n_days: int,
    n_assets: int,
) -> np.ndarray:
    """
    Generate correlated standard normals using Cholesky decomposition.

    Returns
    -------
    Z : (n_paths, n_days, n_assets) correlated standard normals
    """
    # Add small jitter to ensure positive-definiteness
    corr_stable = corr + np.eye(n_assets) * 1e-8
    L = np.linalg.cholesky(corr_stable)           # (n_assets, n_assets)

    Z_indep = np.random.standard_normal((n_paths, n_days, n_assets))
    # Matrix multiply last axis against L.T to impose correlation
    Z_corr = Z_indep @ L.T                         # (n_paths, n_days, n_assets)
    return Z_corr


def run_simulation(
    last_prices: np.ndarray,
    weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    corr: np.ndarray,
    n_paths: int = 10_000,
    n_days: int = 252,
    model: str = "gbm",
    jump_params: dict | None = None,
    seed: int | None = None,
) -> dict:
    """
    Run a full Monte Carlo simulation and return results dict.

    Parameters
    ----------
    last_prices : (n_assets,) current prices used as S0
    weights     : (n_assets,) portfolio weights, must sum to 1
    mu          : (n_assets,) annualised drift
    sigma       : (n_assets,) annualised volatility
    corr        : (n_assets, n_assets) correlation matrix
    n_paths     : number of simulation paths
    n_days      : simulation horizon in trading days
    model       : "gbm" or "jump"
    jump_params : optional dict of JumpDiffusionParams kwargs
    seed        : random seed for reproducibility

    Returns
    -------
    dict with keys:
        asset_paths     : (n_paths, n_days+1, n_assets)
        portfolio_paths : (n_paths, n_days+1)  — portfolio value (starts at 1.0)
        final_values    : (n_paths,)            — terminal portfolio values
        weights         : echoed back
        tickers         : echoed back (if passed)
    """
    if seed is not None:
        np.random.seed(seed)

    n_assets = len(last_prices)
    assert weights.shape == (n_assets,), "weights must match number of assets"
    assert abs(weights.sum() - 1.0) < 1e-6, "weights must sum to 1"

    # Step 1: correlated normals
    Z = _cholesky_normals(corr, n_paths, n_days, n_assets)

    # Step 2: simulate asset paths
    if model == "gbm":
        params = GBMParams(mu=mu, sigma=sigma)
        asset_paths = simulate_gbm(last_prices, params, n_paths, n_days, Z)
    elif model == "jump":
        jp = jump_params or {}
        params = JumpDiffusionParams(mu=mu, sigma=sigma, **jp)
        asset_paths = simulate_jump_diffusion(last_prices, params, n_paths, n_days, Z)
    else:
        raise ValueError(f"Unknown model: '{model}'. Choose 'gbm' or 'jump'.")

    # Step 3: normalise each asset path to start at 1, then weight-sum
    # asset_paths shape: (n_paths, n_days+1, n_assets)
    normalised = asset_paths / last_prices[np.newaxis, np.newaxis, :]
    # Weighted sum across assets → portfolio return index
    portfolio_paths = (normalised * weights[np.newaxis, np.newaxis, :]).sum(axis=2)
    # portfolio_paths shape: (n_paths, n_days+1), starts at 1.0

    return {
        "asset_paths": asset_paths,
        "portfolio_paths": portfolio_paths,
        "final_values": portfolio_paths[:, -1],
        "n_paths": n_paths,
        "n_days": n_days,
        "model": model,
    }
