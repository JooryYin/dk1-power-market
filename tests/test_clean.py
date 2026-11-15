import numpy as np
import pandas as pd
import pytest

from dk1market.clean import find_price_column, find_time_column, missing_hours, to_hourly_prices


def test_hourly_data_is_unchanged():
    raw = pd.DataFrame({
        "HourUTC": ["2024-01-01T00:00:00", "2024-01-01T01:00:00", "2024-01-01T02:00:00"],
        "PriceArea": "DK1",
        "SpotPriceEUR": [50.0, 60.0, 70.0],
    })
    hourly = to_hourly_prices(raw)
    assert list(hourly) == [50.0, 60.0, 70.0]
    assert str(hourly.index.tz) == "UTC"


def test_quarter_hours_are_averaged_to_hours():
    times = pd.date_range("2025-10-01 00:00", periods=8, freq="15min")
    raw = pd.DataFrame({
        "TimeUTC": times.strftime("%Y-%m-%dT%H:%M:%S"),
        "DayAheadPriceEUR": [10, 20, 30, 40, 100, 100, 100, 100],
    })
    hourly = to_hourly_prices(raw)
    np.testing.assert_allclose(hourly.values, [25.0, 100.0])


def test_unsorted_and_duplicate_rows_are_handled():
    raw = pd.DataFrame({
        "HourUTC": ["2024-01-01T01:00:00", "2024-01-01T00:00:00", "2024-01-01T00:00:00"],
        "SpotPriceEUR": [60.0, 50.0, 50.0],
    })
    hourly = to_hourly_prices(raw)
    assert list(hourly) == [50.0, 60.0]


def test_negative_prices_are_kept():
    # Negative prices are real in DK1 (e.g. windy, low-demand hours)
    raw = pd.DataFrame({"HourUTC": ["2024-01-01T00:00:00"], "SpotPriceEUR": [-12.5]})
    assert to_hourly_prices(raw).iloc[0] == -12.5


def test_missing_hours_are_reported():
    raw = pd.DataFrame({
        "HourUTC": ["2024-01-01T00:00:00", "2024-01-01T02:00:00"],
        "SpotPriceEUR": [50.0, 70.0],
    })
    gaps = missing_hours(to_hourly_prices(raw))
    assert list(gaps) == [pd.Timestamp("2024-01-01 01:00", tz="UTC")]


def test_column_detection():
    df = pd.DataFrame(columns=["TimeUTC", "TimeDK", "PriceArea", "DayAheadPriceEUR", "DayAheadPriceDKK"])
    assert find_time_column(df) == "TimeUTC"
    assert find_price_column(df) == "DayAheadPriceEUR"
    assert find_price_column(df, "DKK") == "DayAheadPriceDKK"


def test_missing_price_column_raises():
    df = pd.DataFrame(columns=["HourUTC", "PriceArea"])
    with pytest.raises(ValueError, match="price column"):
        find_price_column(df)
