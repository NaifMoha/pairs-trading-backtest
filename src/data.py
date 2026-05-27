"""Data download helpers.

Uses yfinance to pull historical adjusted closes. yfinance is the de facto
free-data option for U.S. equities and is sufficient for backtesting and
research at the pairs-trading scale.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices. Returns a DataFrame indexed by date."""
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if "Close" in data.columns:
        prices = data["Close"]
    else:
        prices = data
    return prices.dropna(how="all")


def log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    import numpy as np
    return prices.apply(np.log)
