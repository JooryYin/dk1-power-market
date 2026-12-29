"""Build model features for day-ahead price forecasting.

The DK1 day-ahead auction closes at noon the day before delivery. A fair model
may therefore only use information that is known at that moment:
  * calendar information (hour, weekday, month)
  * prices of earlier days (all of yesterday's prices are known)
The price and calendar features follow that rule. The wind and solar inputs are
Energinet's published day-ahead forecasts; their exact publication time is not
verified and may be later than the auction, so results may be a bit optimistic.
"""

from __future__ import annotations

import pandas as pd


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour, weekday, weekend flag and month, using Danish local time.

    Demand follows the Danish clock (work hours, evenings), so local time
    describes the daily pattern better than UTC.
    """
    local = index.tz_convert("Europe/Copenhagen")
    return pd.DataFrame(
        {
            "hour": local.hour,
            "weekday": local.day_of_week,
            "is_weekend": (local.day_of_week >= 5).astype(int),
            "month": local.month,
        },
        index=index,
    )


def price_features(prices: pd.Series) -> pd.DataFrame:
    """Lagged prices that are known before the day-ahead auction."""
    local_day = prices.index.tz_convert("Europe/Copenhagen").normalize()
    daily_mean = prices.groupby(local_day).mean()
    # move each day's mean to the next calendar day (DateOffset respects clock changes)
    daily_mean.index = daily_mean.index + pd.DateOffset(days=1)
    previous_day_mean = pd.Series(local_day, index=prices.index).map(daily_mean)
    return pd.DataFrame(
        {
            "price_lag_24h": prices.shift(24),
            "price_lag_48h": prices.shift(48),
            "price_lag_168h": prices.shift(168),
            "price_prev_day_mean": previous_day_mean.to_numpy(),
        },
        index=prices.index,
    )


def build_features(prices: pd.Series, forecasts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Combine calendar, price and (optional) wind/solar forecast features.

    Returns a table with the target column "price" plus one column per feature.
    Rows with missing values are kept; the model code decides how to handle them.
    """
    table = pd.concat(
        [prices.rename("price"), calendar_features(prices.index), price_features(prices)],
        axis=1,
    )
    if forecasts is not None:
        table = table.join(forecasts, how="left")
    return table
