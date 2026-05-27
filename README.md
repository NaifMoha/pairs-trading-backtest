# Mean-Reversion Pairs-Trading Backtest

A pairs-trading research engine in Python. Tests two equities for cointegration with the Engle-Granger procedure, generates rolling z-score signals on the residual spread, runs an event-driven backtest, and reports Sharpe ratio, maximum drawdown, turnover, and trade count. Includes a parameter sensitivity sweep so you can see how robust the strategy is.

## What's here

- `src/cointegration.py` — Engle-Granger two-step procedure, rolling z-score utility.
- `src/backtest.py` — Stateful position generation from z-score thresholds, P&L computation with transaction costs, performance metrics.
- `src/sensitivity.py` — Grid sweep across lookback windows and entry/exit thresholds. Output is a tidy DataFrame for plotting.
- `src/data.py` — Thin wrapper around `yfinance` to pull adjusted closes.
- `tests/test_backtest.py` — Unit tests on synthetic mean-reverting series and synthetic cointegrated pairs.
- `notebooks/demo.ipynb` — Walkthrough with a real pair (PEP/KO by default).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/
```

```python
from src.data import download_prices, log_prices
from src.cointegration import engle_granger
from src.backtest import BacktestConfig, run_backtest

prices = download_prices(["PEP", "KO"], "2020-01-01", "2024-12-31")
log_p = log_prices(prices)

coint = engle_granger(log_p["PEP"], log_p["KO"])
print(f"alpha={coint.alpha:.4f}  beta={coint.beta:.4f}  ADF p={coint.adf_pvalue:.4f}")

if coint.is_cointegrated:
    cfg = BacktestConfig(lookback=30, z_entry=2.0, z_exit=0.5, cost_bps=1.0)
    result = run_backtest(coint.spread, cfg)
    print(f"Sharpe={result.sharpe:.2f}  MaxDD={result.max_drawdown:.4f}  Trades={result.n_trades}")
```

## Methodology

Position rules are straightforward:

1. Fit the cointegrating regression `Y = alpha + beta * X` once on the full sample. (For production you'd use a rolling re-estimation.)
2. Form the spread `s = Y - (alpha + beta * X)` and compute its rolling z-score.
3. When the z-score exceeds the entry threshold, enter the opposite side of the spread. When it reverts within the exit threshold, close.
4. P&L is computed daily as `position * spread_change`, with a transaction-cost charge applied at each position change.

This is intentionally a simple educational backtest, not a production framework. The honest weaknesses are listed in the next section.

## What this backtest does and doesn't capture

It captures:

- Look-back-window dependence on z-score signal quality
- Threshold sensitivity (entry/exit/stop)
- Round-trip transaction-cost impact
- Drawdown profile and Sharpe across regimes

It does NOT capture (and you should fix before using anything like this for real money):

- Cointegration stability over time. The two-step procedure assumes a fixed beta. In reality you'd re-estimate on a rolling window or use a Kalman filter.
- Slippage and market impact. Costs here are a flat bps charge.
- Position sizing. The backtest uses unit positions. Real sizing should be volatility-targeted.
- Survivorship and look-ahead bias in the universe. The PEP/KO example is hand-picked.
- Pair selection. A real research workflow screens hundreds of pairs and corrects for multiple-comparison bias.

## Roadmap

- Kalman-filtered hedge ratio
- Volatility targeting on position sizing
- Multi-pair portfolio with correlation-aware sizing
- Walk-forward parameter optimization
