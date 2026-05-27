"""Parameter-sensitivity analysis for the pairs-trading strategy."""

from __future__ import annotations

import itertools

import pandas as pd

from .backtest import BacktestConfig, run_backtest


def grid_sweep(
    spread: pd.Series,
    lookbacks: list[int],
    z_entries: list[float],
    z_exits: list[float],
    cost_bps: float = 1.0,
) -> pd.DataFrame:
    """Run the backtest across a grid of (lookback, z_entry, z_exit) combinations.

    Returns a long-format DataFrame with one row per combination.
    """
    rows = []
    for lookback, ze, zx in itertools.product(lookbacks, z_entries, z_exits):
        if zx >= ze:
            continue  # skip invalid combos
        cfg = BacktestConfig(
            lookback=lookback,
            z_entry=ze,
            z_exit=zx,
            cost_bps=cost_bps,
        )
        res = run_backtest(spread, cfg)
        rows.append({
            "lookback": lookback,
            "z_entry": ze,
            "z_exit": zx,
            "sharpe": res.sharpe,
            "max_drawdown": res.max_drawdown,
            "n_trades": res.n_trades,
            "turnover": res.turnover,
            "final_pnl": float(res.cumulative_pnl.iloc[-1]),
        })
    return pd.DataFrame(rows)
