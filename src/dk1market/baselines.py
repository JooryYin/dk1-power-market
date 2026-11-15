"""Simple baseline forecasts and error metrics for hourly prices.

Any forecasting model should beat these baselines; otherwise it adds nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def naive_daily(prices: pd.Series) -> pd.Series:
    """Forecast each hour with the price of the same hour one day earlier."""
    return prices.shift(24).rename("naive_daily")


def naive_weekly(prices: pd.Series) -> pd.Series:
    """Forecast each hour with the price of the same hour one week earlier."""
    return prices.shift(24 * 7).rename("naive_weekly")


def mae(actual: pd.Series, forecast: pd.Series) -> float:
    """Mean absolute error, ignoring hours where either value is missing."""
    err = (actual - forecast).dropna()
    return float(np.abs(err).mean())


def rmse(actual: pd.Series, forecast: pd.Series) -> float:
    """Root mean squared error, ignoring hours where either value is missing."""
    err = (actual - forecast).dropna()
    return float(np.sqrt((err**2).mean()))


def evaluate_baselines(prices: pd.Series) -> pd.DataFrame:
    """Compare the baselines on the same hours (where all forecasts exist)."""
    forecasts = {"naive_daily": naive_daily(prices), "naive_weekly": naive_weekly(prices)}
    common = pd.concat([prices, *forecasts.values()], axis=1).dropna().index
    rows = [
        {
            "model": name,
            "mae": mae(prices[common], fc[common]),
            "rmse": rmse(prices[common], fc[common]),
            "n_hours": len(common),
        }
        for name, fc in forecasts.items()
    ]
    return pd.DataFrame(rows).set_index("model")
