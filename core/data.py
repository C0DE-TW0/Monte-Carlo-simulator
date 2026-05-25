"""
data.py — Market data fetching, preprocessing, and parameter calibration.
Fetches OHLCV from yfinance, computes log returns, annualised drift/vol,
and pairwise correlation matrix. Results are cached locally to avoid
repeated API calls during development.
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data_cache")
TRADING_DAYS = 252


def _cache_path(tickers: list[str], period: str) -> str:
    key = "_".join(sorted(tickers)) + f"_{period}"
    return os.path.join(CACHE_DIR, f"{key}.csv")


def fetch_prices(
    tickers: list[str],
    period: str = "2y",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Return a DataFrame of adjusted closing prices, one column per ticker.
    Reads from local cache unless force_refresh=True or cache is missing.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(tickers, period)

    if not force_refresh and os.path.exists(path):
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
        # Ensure all requested tickers are present
        if all(t in prices.columns for t in tickers):
            return prices[tickers]

    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)

    # yfinance returns MultiIndex columns when >1 ticker
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna()
    prices.to_csv(path)
    return prices[tickers]


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns: ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def calibrate_parameters(
    log_returns: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Annualise drift (μ), volatility (σ), and correlation matrix (ρ)
    from daily log returns.

    Returns
    -------
    mu    : (n_assets,) annualised drift vector
    sigma : (n_assets,) annualised volatility vector
    corr  : (n_assets, n_assets) Pearson correlation matrix
    """
    mu = log_returns.mean().values * TRADING_DAYS
    sigma = log_returns.std().values * np.sqrt(TRADING_DAYS)
    corr = log_returns.corr().values
    return mu, sigma, corr


def load_market_data(
    tickers: list[str],
    period: str = "2y",
    force_refresh: bool = False,
) -> dict:
    """
    Convenience wrapper — returns a dict with prices, returns,
    and calibrated parameters ready for the simulation engine.
    """
    prices = fetch_prices(tickers, period, force_refresh)
    log_returns = compute_log_returns(prices)
    mu, sigma, corr = calibrate_parameters(log_returns)

    return {
        "tickers": tickers,
        "prices": prices,
        "log_returns": log_returns,
        "mu": mu,
        "sigma": sigma,
        "corr": corr,
        "last_prices": prices.iloc[-1].values,
    }
