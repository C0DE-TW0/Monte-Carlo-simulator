"""
Tests for core simulation modules.
Run with: pytest tests/ -v
"""

import numpy as np
import pytest
from core.models import GBMParams, JumpDiffusionParams, simulate_gbm, simulate_jump_diffusion
from core.engine import run_simulation
from core.metrics import (
    value_at_risk, conditional_var, sharpe_ratio,
    max_drawdown, probability_of_loss, compute_all_metrics
)
from portfolio.portfolio import equal_weights, custom_weights, validate_weights


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def basic_params():
    n_assets = 3
    return {
        "last_prices": np.array([150.0, 300.0, 100.0]),
        "weights": equal_weights(n_assets),
        "mu": np.array([0.10, 0.12, 0.08]),
        "sigma": np.array([0.20, 0.25, 0.18]),
        "corr": np.array([
            [1.00, 0.60, 0.40],
            [0.60, 1.00, 0.35],
            [0.40, 0.35, 1.00],
        ]),
    }


# ── GBM tests ─────────────────────────────────────────────────────────────────
class TestGBM:
    def test_output_shape(self, basic_params):
        n_paths, n_days, n_assets = 500, 60, 3
        Z = np.random.standard_normal((n_paths, n_days, n_assets))
        params = GBMParams(mu=basic_params["mu"], sigma=basic_params["sigma"])
        paths = simulate_gbm(basic_params["last_prices"], params, n_paths, n_days, Z)
        assert paths.shape == (n_paths, n_days + 1, n_assets)

    def test_starts_at_S0(self, basic_params):
        n_paths, n_days, n_assets = 100, 30, 3
        Z = np.random.standard_normal((n_paths, n_days, n_assets))
        params = GBMParams(mu=basic_params["mu"], sigma=basic_params["sigma"])
        paths = simulate_gbm(basic_params["last_prices"], params, n_paths, n_days, Z)
        assert np.all(paths[:, 0, :] == basic_params["last_prices"]), "First step must equal S0"

    def test_positive_prices(self, basic_params):
        n_paths, n_days, n_assets = 1000, 252, 3
        Z = np.random.standard_normal((n_paths, n_days, n_assets))
        params = GBMParams(mu=basic_params["mu"], sigma=basic_params["sigma"])
        paths = simulate_gbm(basic_params["last_prices"], params, n_paths, n_days, Z)
        assert np.all(paths > 0), "GBM prices must always be positive"


# ── Engine tests ──────────────────────────────────────────────────────────────
class TestEngine:
    def test_portfolio_starts_at_one(self, basic_params):
        results = run_simulation(**basic_params, n_paths=500, n_days=60, seed=42)
        np.testing.assert_allclose(results["portfolio_paths"][:, 0], 1.0)

    def test_output_keys(self, basic_params):
        results = run_simulation(**basic_params, n_paths=500, n_days=60, seed=42)
        assert "portfolio_paths" in results
        assert "asset_paths" in results
        assert "final_values" in results

    def test_jump_diffusion_runs(self, basic_params):
        results = run_simulation(
            **basic_params, n_paths=200, n_days=30,
            model="jump", seed=42
        )
        assert results["portfolio_paths"].shape == (200, 31)

    def test_invalid_model_raises(self, basic_params):
        with pytest.raises(ValueError):
            run_simulation(**basic_params, model="invalid_model")

    def test_reproducible_with_seed(self, basic_params):
        r1 = run_simulation(**basic_params, n_paths=100, n_days=30, seed=0)
        r2 = run_simulation(**basic_params, n_paths=100, n_days=30, seed=0)
        np.testing.assert_array_equal(
            r1["portfolio_paths"], r2["portfolio_paths"]
        )


# ── Metrics tests ─────────────────────────────────────────────────────────────
class TestMetrics:
    @pytest.fixture
    def synthetic_paths(self):
        np.random.seed(99)
        n_paths, n_days = 5000, 252
        # Random walk starting at 1.0
        daily = np.random.normal(0.0004, 0.01, (n_paths, n_days))
        paths = np.hstack([
            np.ones((n_paths, 1)),
            np.cumprod(1 + daily, axis=1),
        ])
        return paths

    def test_var_monotone(self, synthetic_paths):
        final = synthetic_paths[:, -1]
        var95 = value_at_risk(final, 0.95)
        var99 = value_at_risk(final, 0.99)
        assert var99 >= var95, "VaR(99%) should be >= VaR(95%)"

    def test_cvar_geq_var(self, synthetic_paths):
        final = synthetic_paths[:, -1]
        var = value_at_risk(final, 0.95)
        cvar = conditional_var(final, 0.95)
        assert cvar >= var, "CVaR must be >= VaR (it's the tail mean)"

    def test_prob_of_loss_in_range(self, synthetic_paths):
        p = probability_of_loss(synthetic_paths[:, -1])
        assert 0.0 <= p <= 1.0

    def test_max_drawdown_positive(self, synthetic_paths):
        dd = max_drawdown(synthetic_paths)
        assert dd > 0, "Drawdown should be positive"

    def test_compute_all_metrics_keys(self, synthetic_paths):
        metrics = compute_all_metrics(synthetic_paths)
        assert "VaR (95%)" in metrics
        assert "CVaR (95%)" in metrics
        assert "Sharpe Ratio" in metrics


# ── Portfolio tests ───────────────────────────────────────────────────────────
class TestPortfolio:
    def test_equal_weights_sum_to_one(self):
        w = equal_weights(5)
        assert np.isclose(w.sum(), 1.0)

    def test_custom_weights_normalised(self):
        w = custom_weights([2, 2, 1])  # should auto-normalise
        assert np.isclose(w.sum(), 1.0)

    def test_validation_catches_negative(self):
        errors = validate_weights(np.array([-0.1, 0.6, 0.5]), ["A", "B", "C"])
        assert any("negative" in e.lower() for e in errors)

    def test_validation_catches_wrong_sum(self):
        errors = validate_weights(np.array([0.5, 0.3, 0.1]), ["A", "B", "C"])
        assert any("sum" in e.lower() for e in errors)
