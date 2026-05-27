"""Pairs-trading backtest utilities."""

from .cointegration import engle_granger, rolling_zscore, CointegrationResult
from .backtest import (
    BacktestConfig,
    BacktestResult,
    generate_positions,
    compute_pnl,
    performance_metrics,
    run_backtest,
)
from .sensitivity import grid_sweep

__all__ = [
    "engle_granger",
    "rolling_zscore",
    "CointegrationResult",
    "BacktestConfig",
    "BacktestResult",
    "generate_positions",
    "compute_pnl",
    "performance_metrics",
    "run_backtest",
    "grid_sweep",
]
