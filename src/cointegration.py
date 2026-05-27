"""
Engle-Granger cointegration tests for pairs trading.

The procedure:
  1. Fit OLS  Y_t = alpha + beta * X_t + e_t
  2. Test the residuals e_t for stationarity (ADF test). If they're stationary,
     X and Y are cointegrated and the spread is mean-reverting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller


@dataclass(frozen=True)
class CointegrationResult:
    alpha: float
    beta: float
    spread: pd.Series
    adf_stat: float
    adf_pvalue: float
    is_cointegrated: bool


def engle_granger(
    y: pd.Series,
    x: pd.Series,
    significance: float = 0.05,
) -> CointegrationResult:
    """Run the two-step Engle-Granger procedure.

    Returns the OLS coefficients, the residual spread, ADF stat / pvalue, and a
    boolean flag indicating cointegration at the given significance level.
    """
    if len(y) != len(x):
        raise ValueError("Series must have the same length.")

    X = sm.add_constant(x.values)
    model = sm.OLS(y.values, X).fit()
    alpha, beta = model.params[0], model.params[1]

    spread = y - (alpha + beta * x)
    spread.name = "spread"

    adf_stat, adf_pvalue, *_ = adfuller(spread.dropna(), autolag="AIC")
    return CointegrationResult(
        alpha=alpha,
        beta=beta,
        spread=spread,
        adf_stat=adf_stat,
        adf_pvalue=adf_pvalue,
        is_cointegrated=adf_pvalue < significance,
    )


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    """Rolling z-score of the spread."""
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std(ddof=0)
    return (spread - mean) / std
