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
    """Return the UTC time column, e.g. "HourUTC" or "TimeUTC".

    Some datasets also have a "TimestampUTC" column (when a forecast was made);
    that is not the time the value is valid for, so it is skipped.
    """
    candidates = [
        c for c in df.columns
        if c.upper().endswith("UTC") and not c.upper().startswith("TIMESTAMP")
    ]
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


# Forecast types in the "Forecasts_Hour" dataset and the column names used here
FORECAST_TYPES = {
    "Offshore Wind": "wind_offshore_mwh",
    "Onshore Wind": "wind_onshore_mwh",
    "Solar": "solar_mwh",
}


def to_hourly_forecasts(df: pd.DataFrame, value_column: str = "ForecastDayAhead") -> pd.DataFrame:
    """Convert raw "Forecasts_Hour" records to one hourly table in UTC.

    The dataset has one row per hour and forecast type (offshore wind, onshore
    wind, solar). The day-ahead forecast is used instead of actual production,
    which would leak the real outcome. Its exact publication time is not verified
    and may be later than the auction at noon.

    Returns columns wind_offshore_mwh, wind_onshore_mwh, solar_mwh and wind_total_mwh.
    """
    missing = {"ForecastType", value_column} - set(df.columns)
    if missing:
        raise ValueError(f"Columns {sorted(missing)} not found; columns are {list(df.columns)}")
    time_col = find_time_column(df)

    data = pd.DataFrame({
        "time_utc": pd.to_datetime(df[time_col], utc=True),
        "type": df["ForecastType"].map(FORECAST_TYPES),
        "value": pd.to_numeric(df[value_column], errors="coerce"),
    }).dropna(subset=["type"])
    table = data.pivot_table(index="time_utc", columns="type", values="value", aggfunc="mean")
    table = table.resample("1h").mean()
    for col in FORECAST_TYPES.values():
        if col not in table.columns:
            table[col] = float("nan")
    table = table[list(FORECAST_TYPES.values())]
    table["wind_total_mwh"] = table["wind_offshore_mwh"] + table["wind_onshore_mwh"]
    table.columns.name = None
    return table
