"""
metrics.py — Risk and performance metrics computed from simulation results.

All functions operate on the portfolio_paths array:
    shape (n_paths, n_days+1), values are portfolio return index (starts at 1.0)
"""

import numpy as np


def value_at_risk(final_values: np.ndarray, confidence: float = 0.95) -> float:
    """
    Historical VaR: the loss not exceeded with `confidence` probability.
    Returns as a positive number (i.e. 0.08 means 8% loss).

    VaR = 1 - percentile(final_values, 1 - confidence)
    """
    return float(1 - np.percentile(final_values, (1 - confidence) * 100))


def conditional_var(final_values: np.ndarray, confidence: float = 0.95) -> float:
    """
    CVaR / Expected Shortfall: mean loss in the worst (1-confidence) tail.
    More conservative and coherent than VaR.
    """
    threshold = np.percentile(final_values, (1 - confidence) * 100)
    tail = final_values[final_values <= threshold]
    return float(1 - tail.mean())


def sharpe_ratio(
    portfolio_paths: np.ndarray,
    risk_free_rate: float = 0.05,
    trading_days: int = 252,
) -> float:
    """
    Annualised Sharpe Ratio across simulated paths.
    Uses the median path as the representative return.
    """
    # Daily returns from the median path
    median_path = np.median(portfolio_paths, axis=0)
    daily_returns = np.diff(median_path) / median_path[:-1]
    ann_return = np.mean(daily_returns) * trading_days
    ann_vol = np.std(daily_returns) * np.sqrt(trading_days)
    if ann_vol == 0:
        return 0.0
    return float((ann_return - risk_free_rate) / ann_vol)


def max_drawdown(portfolio_paths: np.ndarray) -> float:
    """
    Expected maximum drawdown: average of the worst peak-to-trough
    decline across all simulated paths.
    """
    drawdowns = []
    for path in portfolio_paths:
        peak = np.maximum.accumulate(path)
        dd = (path - peak) / peak
        drawdowns.append(dd.min())
    return float(-np.mean(drawdowns))  # return as positive number


def probability_of_loss(final_values: np.ndarray, threshold: float = 1.0) -> float:
    """
    Fraction of paths where portfolio ends below `threshold`.
    Default threshold=1.0 means any loss from initial value.
    """
    return float((final_values < threshold).mean())


def probability_of_ruin(final_values: np.ndarray, ruin_level: float = 0.5) -> float:
    """
    Fraction of paths where portfolio loses more than (1 - ruin_level).
    Default: probability of losing more than 50%.
    """
    return float((final_values < ruin_level).mean())


def expected_return(final_values: np.ndarray) -> float:
    """Mean annualised return implied by terminal portfolio values."""
    return float(final_values.mean() - 1)


def compute_all_metrics(
    portfolio_paths: np.ndarray,
    confidence_levels: list[float] = [0.95, 0.99],
    risk_free_rate: float = 0.05,
) -> dict:
    """
    Compute the full metrics suite and return as a flat dict.
    Suitable for display in the Streamlit dashboard.
    """
    final_values = portfolio_paths[:, -1]
    metrics = {
        "Expected Return": f"{expected_return(final_values):.2%}",
        "Sharpe Ratio": f"{sharpe_ratio(portfolio_paths, risk_free_rate):.3f}",
        "Max Drawdown (avg)": f"{max_drawdown(portfolio_paths):.2%}",
        "Prob. of Any Loss": f"{probability_of_loss(final_values):.2%}",
        "Prob. of Ruin (>50% loss)": f"{probability_of_ruin(final_values):.2%}",
    }
    for cl in confidence_levels:
        label = f"{int(cl * 100)}%"
        metrics[f"VaR ({label})"] = f"{value_at_risk(final_values, cl):.2%}"
        metrics[f"CVaR ({label})"] = f"{conditional_var(final_values, cl):.2%}"

    # Raw floats for charting
    metrics["_final_values"] = final_values
    metrics["_portfolio_paths"] = portfolio_paths
    return metrics
