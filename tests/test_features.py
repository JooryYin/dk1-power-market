import numpy as np
import pandas as pd

from dk1market.features import build_features, calendar_features, price_features


def hourly_prices(days=10, start="2025-01-06"):
    index = pd.date_range(start, periods=24 * days, freq="1h", tz="UTC")
    return pd.Series(np.arange(len(index), dtype=float), index=index, name="price_eur_mwh")


def test_calendar_uses_danish_local_time():
    # 2025-01-06 00:00 UTC is 01:00 in Copenhagen (winter time, UTC+1)
    index = pd.DatetimeIndex(["2025-01-06 00:00"], tz="UTC")
    cal = calendar_features(index)
    assert cal.loc[index[0], "hour"] == 1
    assert cal.loc[index[0], "weekday"] == 0  # Monday
    assert cal.loc[index[0], "is_weekend"] == 0


def test_price_lags_only_use_the_past():
    prices = hourly_prices()
    feats = price_features(prices)
    t = prices.index[200]
    assert feats.loc[t, "price_lag_24h"] == prices.iloc[200 - 24]
    assert feats.loc[t, "price_lag_168h"] == prices.iloc[200 - 168]
    # the first week has no weekly lag
    assert feats["price_lag_168h"].iloc[:168].isna().all()


def test_previous_day_mean_is_yesterdays_mean():
    prices = hourly_prices()
    feats = price_features(prices)
    local_day = prices.index.tz_convert("Europe/Copenhagen").normalize()
    day3 = local_day.unique()[3]
    day2 = local_day.unique()[2]
    expected = prices[local_day == day2].mean()
    assert np.allclose(feats.loc[local_day == day3, "price_prev_day_mean"], expected)


def test_build_features_joins_forecasts():
    prices = hourly_prices(days=2)
    forecasts = pd.DataFrame({"wind_total_mwh": 100.0}, index=prices.index[:24])
    table = build_features(prices, forecasts)
    assert "price" in table and "wind_total_mwh" in table
    assert table["wind_total_mwh"].iloc[:24].eq(100.0).all()
    assert table["wind_total_mwh"].iloc[24:].isna().all()
