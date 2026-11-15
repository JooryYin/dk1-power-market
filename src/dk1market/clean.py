"""Clean raw price data into one hourly time series.

Energinet publishes day-ahead prices in two datasets:
  * "Elspotprices": hourly prices (columns HourUTC, SpotPriceEUR, ...)
  * "DayAheadPrices": the newer dataset, 15-minute prices since the European
    switch to 15-minute market time units in autumn 2025.
The functions below find the time and price columns in either dataset, so the
rest of the project does not depend on the exact column names.
"""

from __future__ import annotations

import pandas as pd


def find_time_column(df: pd.DataFrame) -> str:
    """Return the UTC time column, e.g. "HourUTC" or "TimeUTC"."""
    candidates = [c for c in df.columns if c.upper().endswith("UTC")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one UTC time column, found {candidates}")
    return candidates[0]


def find_price_column(df: pd.DataFrame, currency: str = "EUR") -> str:
    """Return the price column in the given currency, e.g. "SpotPriceEUR"."""
    candidates = [c for c in df.columns if "PRICE" in c.upper() and c.upper().endswith(currency)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {currency} price column, found {candidates}")
    return candidates[0]


def to_hourly_prices(df: pd.DataFrame, currency: str = "EUR") -> pd.Series:
    """Convert raw API records to an hourly price series (EUR/MWh) in UTC.

    Steps:
      1. parse the time column as UTC and sort it
      2. drop exact duplicate timestamps
      3. average 15-minute prices to hourly prices (hourly data is unchanged)
    """
    time_col = find_time_column(df)
    price_col = find_price_column(df, currency)

    series = pd.Series(
        pd.to_numeric(df[price_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(df[time_col], utc=True),
        name=f"price_{currency.lower()}_mwh",
    ).sort_index()
    series = series[~series.index.duplicated(keep="first")]
    hourly = series.resample("1h").mean()
    hourly.index.name = "time_utc"
    return hourly


def missing_hours(series: pd.Series) -> pd.DatetimeIndex:
    """Return the hours inside the series' range that have no value."""
    return series.index[series.isna()]
