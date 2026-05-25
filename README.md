# Monte Carlo Portfolio Risk Simulator

A quantitative risk analysis tool that simulates multi-asset portfolio behaviour
using stochastic differential equation models, with Cholesky-decomposed correlated
Brownian motion for realistic cross-asset dynamics.

## Features

- **Two simulation models**: Geometric Brownian Motion and Merton Jump-Diffusion
- **Correlated multi-asset simulation** via Cholesky decomposition of the empirical correlation matrix
- **Risk metrics**: VaR, CVaR/Expected Shortfall, Sharpe Ratio, Max Drawdown, Probability of Ruin
- **Live market data** calibration via `yfinance` — drift and volatility estimated from historical returns
- **Interactive Streamlit UI** with fan charts, terminal distribution, correlation heatmap
- **Vectorised NumPy engine** — 10,000 paths in under 1 second

## Setup

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

## Run Tests

```bash
pytest tests/ -v
```

## Methodology

### Asset Price Model — GBM

Each asset follows Geometric Brownian Motion:

```
dS = μS dt + σS dW
```

Discretised as:

```
S(t+dt) = S(t) · exp((μ - σ²/2)dt + σ√dt · Z)
```

where Z ~ N(0,1).

### Jump-Diffusion Extension — Merton (1976)

Adds a compound Poisson jump process to capture crash risk:

```
dS = (μ - λk)S dt + σS dW + S dJ
```

- λ: average number of jumps per year
- k = E[eʲ - 1]: expected relative jump size
- J: compound Poisson process with log-normal jump sizes

### Correlated Multi-Asset Simulation

To simulate N correlated assets, the engine:

1. Computes the empirical correlation matrix ρ from historical log returns
2. Performs Cholesky decomposition: ρ = LL^T
3. Generates i.i.d. standard normals Z ~ N(0, I)
4. Transforms: Z_corr = Z @ L^T, giving Z_corr ~ N(0, ρ)

This preserves the historical cross-asset correlation structure throughout
the simulation horizon.

### Portfolio Aggregation

Portfolio value is computed as the weighted sum of normalised asset paths:

```
V(t) = Σᵢ wᵢ · Sᵢ(t) / Sᵢ(0)
```

### Risk Metrics

| Metric | Definition |
|---|---|
| VaR (α) | Loss level not exceeded with probability α |
| CVaR (α) | Expected loss given loss exceeds VaR(α) |
| Sharpe Ratio | (E[R] - Rf) / σ(R), annualised from median path |
| Max Drawdown | Average worst peak-to-trough decline across all paths |
| Prob. of Ruin | Fraction of paths ending below 50% of initial value |

## Project Structure

```
monte-carlo-simulator/
├── core/
│   ├── data.py       # yfinance data fetching & parameter calibration
│   ├── models.py     # GBM and Merton Jump-Diffusion implementations
│   ├── engine.py     # Vectorised MC engine with Cholesky correlation
│   └── metrics.py    # VaR, CVaR, Sharpe, MDD, Prob. of Ruin
├── portfolio/
│   └── portfolio.py  # Weight schemes and portfolio analytics
├── app/
│   ├── main.py       # Streamlit entry point
│   └── charts.py     # Plotly chart builders
└── tests/
    └── test_core.py  # pytest test suite
```
