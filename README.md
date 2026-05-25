# Monte Carlo Portfolio Risk Simulator

Simulate multi-asset portfolio risk using Geometric Brownian Motion and Merton Jump-Diffusion, with Cholesky-decomposed correlated Brownian motion so assets actually move together the way they do in real markets.

Built in Python with a Streamlit UI. Runs 10,000 paths in under a second.

---

<img width="1377" height="513" alt="image" src="https://github.com/user-attachments/assets/7b10301f-06ec-436b-bf79-b237e884ef89" />
*Portfolio path fan chart — P5/P25/P75/P95 percentile bands over 252 trading days*

---

## What it does

Pull live price data from Yahoo Finance, calibrate drift and volatility from historical returns, then simulate thousands of possible futures for your portfolio. The output is a set of risk metrics (VaR, CVaR, Sharpe, Max Drawdown) and four interactive charts.

The core math is in `core/engine.py`:

1. Compute the empirical correlation matrix from historical log returns
2. Cholesky-decompose it: `ρ = LL^T`
3. Generate i.i.d. standard normals `Z`
4. Transform: `Z_corr = Z @ L.T`

That's it. Every asset path is correlated to the others the same way the historical data says they should be.

---

## Models

**Geometric Brownian Motion** (default)

The Black-Scholes assumption. Asset price follows:

```
S(t+dt) = S(t) · exp((μ - σ²/2)dt + σ√dt · Z)
```

Good for baseline risk estimation.

**Merton Jump-Diffusion**

Adds Poisson-distributed jumps on top of GBM. Better for assets prone to sudden drops — earnings shocks, macro events, that kind of thing.

```
dS = (μ - λk)S dt + σS dW + S dJ
```

Where λ is jump intensity (jumps per year), and k is the expected relative jump size. The drift is compensated so the expected path still follows μ.

---

## Screenshots

### Fan Chart
<img width="1377" height="513" alt="image" src="https://github.com/user-attachments/assets/41245f58-844b-43ba-895d-6414582d088d" />

### Terminal Value Distribution
<img width="1376" height="508" alt="image" src="https://github.com/user-attachments/assets/015d5365-c14b-4667-b46e-59ba1c137abc" />

### Correlation Heatmap
<img width="1373" height="478" alt="image" src="https://github.com/user-attachments/assets/3cbd262e-60fa-4901-a8fc-5868934f852f" />

### Asset Paths
<img width="1378" height="516" alt="image" src="https://github.com/user-attachments/assets/67dbe380-4fa1-4d95-9f24-b4c935863279" />

---

## Usage

The sidebar controls everything:

- **Tickers** — any Yahoo Finance symbol, comma-separated (e.g. `AAPL, MSFT, GOOGL, JPM`)
- **Weights** — equal weight by default, or enter custom weights (auto-normalised)
- **Paths** — 1,000 to 20,000; 10,000 is the sweet spot between speed and accuracy
- **Horizon** — 21 to 504 trading days (252 ≈ 1 year)
- **Model** — GBM or Jump-Diffusion (with configurable λ, μⱼ, σⱼ)
- **Confidence** — 90%, 95%, or 99% for VaR/CVaR
- **Data period** — 1y to 5y of historical data for calibration

Price data is cached locally after the first fetch, so repeated runs with the same tickers are fast.
<img width="1919" height="1079" alt="image" src="https://github.com/user-attachments/assets/779357a4-530e-4005-931f-d112aeb9cc81" />
---

## Risk metrics

| Metric | What it means |
|---|---|
| VaR (95%) | The loss you won't exceed 95% of the time |
| CVaR (95%) | The average loss when things do go past VaR |
| Sharpe Ratio | Return per unit of risk, annualised from the median path |
| Max Drawdown | Average worst peak-to-trough across all paths |
| Prob. of Any Loss | Fraction of paths ending below the starting value |
| Prob. of Ruin | Fraction of paths losing more than 50% |

---

## Project structure

```
monte-carlo-simulator/
├── core/
│   ├── data.py       # yfinance fetch, caching, parameter calibration
│   ├── models.py     # GBM and Merton Jump-Diffusion
│   ├── engine.py     # vectorised MC engine, Cholesky correlation
│   └── metrics.py    # VaR, CVaR, Sharpe, Max Drawdown
├── portfolio/
│   └── portfolio.py  # weight schemes, validation, portfolio analytics
├── app/
│   ├── main.py       # Streamlit entry point
│   └── charts.py     # Plotly chart builders
└── tests/
    └── test_core.py  # 17 pytest tests
```

---

## Tests

```bash
pytest tests/ -v
```

17 tests covering model outputs, engine correctness, metric edge cases, and weight validation.

---

## Data Flow
```bash
yfinance → data.py → calibrate μ, σ, ρ
                          ↓
              models.py (GBM / Jump-Diffusion)
                          ↓
              engine.py (vectorized simulation)
                          ↓
         ┌────────────────┴───────────────┐
    metrics.py                       charts.py
    (VaR, CVaR, Sharpe)         (fan chart, histogram)
         └────────────────┬───────────────┘
                     Streamlit UI
```

## Stack

- `numpy` — vectorised simulation
- `yfinance` — market data
- `streamlit` — UI
- `plotly` — charts
- `scipy` — statistical utilities
- `pytest` — testing

---

## Notes

The simulator assumes log-normal asset returns (GBM) or log-normal plus jumps (MJDM). Neither model accounts for stochastic volatility, mean reversion, or regime changes. For actual trading decisions, treat the output as a rough distributional sketch, not a forecast.

VaR and CVaR are computed from the terminal distribution of simulated paths, not from historical returns directly. The calibration period matters — a 1-year window during a bull run will underestimate downside risk compared to a 5-year window that includes a correction.
