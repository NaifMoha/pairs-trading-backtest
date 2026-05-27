"""Tests for the pairs-trading backtest engine."""

import numpy as np
import pandas as pd

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.backtest import (
    BacktestConfig, generate_positions, compute_pnl, performance_metrics, run_backtest,
)
from src.cointegration import rolling_zscore, engle_granger


def make_mean_reverting_spread(n: int = 1000, seed: int = 42) -> pd.Series:
    """Generate an AR(1) spread with phi=0.95 (mean-reverting)."""
    rng = np.random.default_rng(seed)
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.95 * spread[t-1] + rng.normal(0, 1)
    return pd.Series(spread, index=pd.date_range("2020-01-01", periods=n, freq="B"))


def test_zscore_centered():
    spread = make_mean_reverting_spread()
    z = rolling_zscore(spread, window=30).dropna()
    # Mean of z-scores should be close to zero
    assert abs(z.mean()) < 0.2


def test_position_generation():
    """Z-score above entry should produce a short-spread (negative) position."""
    z = pd.Series([0, 0, 2.5, 2.5, 0.0, -0.1, -2.5, -2.5, 0])
    cfg = BacktestConfig(z_entry=2.0, z_exit=0.5)
    positions = generate_positions(z, cfg)
    assert positions.iloc[2] == -1  # entered short-spread
    assert positions.iloc[5] == 0   # exited
    assert positions.iloc[6] == 1   # entered long-spread


def test_backtest_runs_on_mean_reverting_series():
    spread = make_mean_reverting_spread(n=500)
    cfg = BacktestConfig(lookback=20, z_entry=1.5, z_exit=0.5, cost_bps=0.0)
    res = run_backtest(spread, cfg)
    # With zero costs and a mean-reverting spread, we expect positive expected pnl
    # and at least a few trades over 500 days.
    assert res.n_trades > 0
    assert res.pnl.std(ddof=0) > 0


def test_engle_granger_on_cointegrated_series():
    """Two series sharing a common stochastic trend should test cointegrated."""
    rng = np.random.default_rng(0)
    n = 500
    common = rng.normal(0, 1, n).cumsum()
    noise_x = rng.normal(0, 1, n)
    noise_y = rng.normal(0, 1, n)
    x = pd.Series(common + noise_x)
    y = pd.Series(2.0 * common + noise_y)
    res = engle_granger(y, x, significance=0.05)
    assert res.is_cointegrated
    assert abs(res.beta - 2.0) < 0.3
