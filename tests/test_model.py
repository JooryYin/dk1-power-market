import numpy as np
import pandas as pd
import pytest

from dk1market.features import build_features
from dk1market.model import backtest


def synthetic_market(days=42, seed=0):
    """Prices driven by a daily pattern and by wind: more wind, lower price."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-06", periods=24 * days, freq="1h", tz="UTC")
    wind = rng.uniform(0, 3000, len(index))
    daily = 20 * np.sin(2 * np.pi * index.hour / 24)
    price = 80 + daily - 0.02 * wind + rng.normal(0, 3, len(index))
    prices = pd.Series(price, index=index, name="price_eur_mwh")
    forecasts = pd.DataFrame({"wind_total_mwh": wind}, index=index)
    return prices, forecasts


def test_backtest_returns_scores_on_same_hours():
    prices, forecasts = synthetic_market()
    predictions, scores = backtest(build_features(prices, forecasts), n_folds=2)
    assert set(scores.index) == {"naive_daily", "naive_weekly", "gradient_boosting"}
    assert len(predictions) == 2 * 24 * 7
    assert scores["n_hours"].nunique() == 1


def test_model_beats_baselines_when_wind_matters():
    prices, forecasts = synthetic_market()
    _, scores = backtest(build_features(prices, forecasts), n_folds=2)
    assert scores.loc["gradient_boosting", "mae"] < scores.loc["naive_daily", "mae"]


def test_training_data_is_always_before_test_week():
    prices, forecasts = synthetic_market()
    predictions, _ = backtest(build_features(prices, forecasts), n_folds=3)
    weeks = predictions.groupby("fold").apply(lambda d: (d.index.min(), d.index.max()))
    starts = [w[0] for w in weeks]
    assert starts == sorted(starts)


def test_too_little_data_raises():
    prices, forecasts = synthetic_market(days=10)
    with pytest.raises(ValueError, match="Not enough data"):
        backtest(build_features(prices, forecasts), n_folds=4)
