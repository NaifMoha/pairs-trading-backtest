"""
Pairs-trading backtest engine.

Position rules:
  - Enter short-spread when z > z_entry, long-spread when z < -z_entry
  - Exit when |z| < z_exit
  - Optional stop-loss when |z| > z_stop (closes position to avoid blow-ups)

A "short-spread" position is short Y and long beta*X.
A "long-spread" position is long Y and short beta*X.

Returns are computed daily on the spread value, scaled by transaction costs
applied at each position change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    lookback: int = 30        # rolling window for z-score
    z_entry: float = 2.0      # entry threshold (in std)
    z_exit: float = 0.5       # exit threshold
    z_stop: float | None = None  # optional stop-loss threshold
    cost_bps: float = 1.0     # round-trip transaction cost in bps per leg


@dataclass(frozen=True)
class BacktestResult:
    positions: pd.Series       # daily position: +1 long-spread, -1 short, 0 flat
    spread: pd.Series          # raw spread y - (alpha + beta*x)
    z: pd.Series               # rolling z-score
    pnl: pd.Series             # daily P&L (in spread units)
    cumulative_pnl: pd.Series  # cumulative P&L
    sharpe: float
    max_drawdown: float
    turnover: float            # mean abs change in position per day
    n_trades: int


def generate_positions(z: pd.Series, cfg: BacktestConfig) -> pd.Series:
    """Stateful position generation from z-score.

    Logic:
      - If flat and z > z_entry: go short (position = -1, expecting reversion down)
      - If flat and z < -z_entry: go long (position = +1, expecting reversion up)
      - If in position and |z| < z_exit: exit
      - If in position and |z| > z_stop (when set): exit
    """
    positions = np.zeros(len(z))
    state = 0  # 0 flat, +1 long, -1 short

    for t in range(len(z)):
        zt = z.iloc[t]
        if np.isnan(zt):
            positions[t] = 0
            state = 0
            continue

        if state == 0:
            if zt > cfg.z_entry:
                state = -1
            elif zt < -cfg.z_entry:
                state = 1
        else:
            if abs(zt) < cfg.z_exit:
                state = 0
            elif cfg.z_stop is not None and abs(zt) > cfg.z_stop:
                state = 0
        positions[t] = state
    return pd.Series(positions, index=z.index, name="position")


def compute_pnl(spread: pd.Series, positions: pd.Series, cost_bps: float) -> pd.Series:
    """Daily P&L on the spread, with transaction costs at position changes.

    Costs are applied as a flat bps charge on each unit of position change.
    For a research backtest we treat the spread as a single tradeable unit;
    in production you'd split into the two legs and apply costs to each.
    """
    spread_change = spread.diff().fillna(0.0)
    raw_pnl = positions.shift(1).fillna(0.0) * spread_change
    pos_change = positions.diff().abs().fillna(0.0)
    cost = pos_change * (cost_bps / 10_000.0)
    return raw_pnl - cost


def performance_metrics(pnl: pd.Series, positions: pd.Series) -> dict:
    """Compute Sharpe, max drawdown, turnover, and trade count."""
    cumulative = pnl.cumsum()
    if pnl.std(ddof=0) > 0:
        sharpe = (pnl.mean() / pnl.std(ddof=0)) * np.sqrt(252)
    else:
        sharpe = 0.0
    drawdown = cumulative - cumulative.cummax()
    max_dd = drawdown.min()
    turnover = positions.diff().abs().mean()
    # Count trades as transitions where the position changes from 0 to non-zero
    transitions = positions.diff().fillna(0)
    n_trades = int(((transitions != 0) & (positions.shift(1).fillna(0) == 0)).sum())
    return {
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "turnover": float(turnover),
        "n_trades": n_trades,
    }


def run_backtest(spread: pd.Series, cfg: BacktestConfig) -> BacktestResult:
    """End-to-end backtest from a spread series."""
    from .cointegration import rolling_zscore
    z = rolling_zscore(spread, cfg.lookback)
    positions = generate_positions(z, cfg)
    pnl = compute_pnl(spread, positions, cfg.cost_bps)
    metrics = performance_metrics(pnl, positions)
    return BacktestResult(
        positions=positions,
        spread=spread,
        z=z,
        pnl=pnl,
        cumulative_pnl=pnl.cumsum(),
        sharpe=metrics["sharpe"],
        max_drawdown=metrics["max_drawdown"],
        turnover=metrics["turnover"],
        n_trades=metrics["n_trades"],
    )
