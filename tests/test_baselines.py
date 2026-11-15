import numpy as np
import pandas as pd
import pytest

from dk1market.baselines import evaluate_baselines, mae, naive_daily, rmse


def hourly(values, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="1h", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def test_naive_daily_uses_same_hour_yesterday():
    prices = hourly(np.arange(48))
    forecast = naive_daily(prices)
    assert np.isnan(forecast.iloc[23])          # no yesterday for day 1
    assert forecast.iloc[24] == prices.iloc[0]  # day 2, 00:00 -> day 1, 00:00


def test_metrics_on_known_errors():
    actual = hourly([10, 20, 30])
    forecast = hourly([12, 18, 30])             # errors: -2, +2, 0
    assert mae(actual, forecast) == pytest.approx(4 / 3)
    assert rmse(actual, forecast) == pytest.approx(np.sqrt(8 / 3))


def test_perfect_daily_pattern_gives_zero_daily_error():
    # The same 24-hour profile every day: yesterday is a perfect forecast
    day = np.linspace(40, 90, 24)
    prices = hourly(np.tile(day, 10))
    result = evaluate_baselines(prices)
    assert result.loc["naive_daily", "mae"] == pytest.approx(0)


def test_baselines_are_compared_on_the_same_hours():
    prices = hourly(np.random.default_rng(0).normal(60, 15, 24 * 14))
    result = evaluate_baselines(prices)
    assert result["n_hours"].nunique() == 1
    assert result["n_hours"].iloc[0] == 24 * 14 - 24 * 7
