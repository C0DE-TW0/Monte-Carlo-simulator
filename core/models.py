"""
models.py — Stochastic process models for asset price simulation.

Supported models
----------------
GBM  : Geometric Brownian Motion  — standard Black-Scholes assumption
MJDM : Merton Jump-Diffusion      — adds Poisson-distributed price jumps,
                                    better captures crash/spike risk

Both models accept correlated Brownian increments produced by the engine
(via Cholesky decomposition) so multi-asset correlation is preserved.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class GBMParams:
    """Parameters for Geometric Brownian Motion."""
    mu: np.ndarray      # (n_assets,) annualised drift
    sigma: np.ndarray   # (n_assets,) annualised volatility
    dt: float = 1 / 252  # daily time step


@dataclass
class JumpDiffusionParams:
    """Parameters for Merton Jump-Diffusion on top of GBM."""
    mu: np.ndarray
    sigma: np.ndarray
    lam: float = 5.0    # expected number of jumps per year
    mu_j: float = -0.05  # mean log jump size (negative → crash bias)
    sigma_j: float = 0.08  # std dev of log jump size
    dt: float = 1 / 252


def simulate_gbm(
    S0: np.ndarray,
    params: GBMParams,
    n_paths: int,
    n_days: int,
    Z: np.ndarray,
) -> np.ndarray:
    """
    Vectorised GBM simulation.

    Parameters
    ----------
    S0     : (n_assets,) initial asset prices
    params : GBMParams
    n_paths: number of Monte Carlo paths
    n_days : simulation horizon in trading days
    Z      : (n_paths, n_days, n_assets) correlated standard normals

    Returns
    -------
    paths  : (n_paths, n_days + 1, n_assets) price paths
             paths[:, 0, :] == S0
    """
    mu = params.mu
    sigma = params.sigma
    dt = params.dt
    n_assets = len(S0)

    # Drift and diffusion terms — shape broadcast over (n_paths, n_days, n_assets)
    drift = (mu - 0.5 * sigma ** 2) * dt          # (n_assets,)
    diffusion = sigma * np.sqrt(dt) * Z            # (n_paths, n_days, n_assets)

    log_increments = drift + diffusion             # (n_paths, n_days, n_assets)

    # Prepend zeros so cumsum gives log-price relative to S0
    log_returns = np.concatenate(
        [np.zeros((n_paths, 1, n_assets)), log_increments], axis=1
    )
    log_paths = np.cumsum(log_returns, axis=1)     # (n_paths, n_days+1, n_assets)
    paths = S0 * np.exp(log_paths)
    return paths


def simulate_jump_diffusion(
    S0: np.ndarray,
    params: JumpDiffusionParams,
    n_paths: int,
    n_days: int,
    Z: np.ndarray,
) -> np.ndarray:
    """
    Merton Jump-Diffusion: GBM + compound Poisson jump process.

    Jumps are drawn independently per asset (jumps are idiosyncratic);
    the GBM component uses correlated normals from Z.
    """
    mu = params.mu
    sigma = params.sigma
    lam = params.lam
    mu_j = params.mu_j
    sigma_j = params.sigma_j
    dt = params.dt
    n_assets = len(S0)

    # Compensated drift (adjust μ so E[S] follows the original drift)
    k = np.exp(mu_j + 0.5 * sigma_j ** 2) - 1   # expected jump factor - 1
    drift = (mu - 0.5 * sigma ** 2 - lam * k) * dt

    diffusion = sigma * np.sqrt(dt) * Z           # (n_paths, n_days, n_assets)

    # Jump component: Poisson number of jumps × log-normal jump sizes
    n_jumps = np.random.poisson(lam * dt, size=(n_paths, n_days, n_assets))
    jump_sizes = np.random.normal(
        mu_j * n_jumps,
        sigma_j * np.sqrt(np.maximum(n_jumps, 0)),
        size=(n_paths, n_days, n_assets),
    )

    log_increments = drift + diffusion + jump_sizes

    log_returns = np.concatenate(
        [np.zeros((n_paths, 1, n_assets)), log_increments], axis=1
    )
    log_paths = np.cumsum(log_returns, axis=1)
    paths = S0 * np.exp(log_paths)
    return paths
