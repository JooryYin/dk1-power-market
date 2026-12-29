"""Machine-learning model and rolling-origin backtest.

Rolling-origin backtest: for each test week, the model is trained only on data
before that week and then predicts the week. This mimics how the model would be
used in practice, and it is compared with the naive baselines on the same hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .baselines import mae, rmse

TARGET = "price"


def make_model(random_state: int = 0) -> HistGradientBoostingRegressor:
    """Gradient-boosted trees: handle missing values and non-linear effects
    (e.g. prices falling sharply when wind production is very high)."""
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=random_state)


def backtest(
    table: pd.DataFrame,
    n_folds: int = 4,
    test_hours: int = 24 * 7,
    min_train_hours: int = 24 * 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a rolling-origin backtest over the last n_folds weeks of the table.

    Returns (predictions, scores):
      predictions: one row per test hour with actual price and each model's forecast
      scores: MAE and RMSE per model, all computed on the same hours
    """
    table = table.dropna(subset=[TARGET, "price_lag_24h", "price_lag_168h"])
    features = [c for c in table.columns if c != TARGET]
    n = len(table)
    first_test = n - n_folds * test_hours
    if first_test < min_train_hours:
        raise ValueError(
            f"Not enough data: {n} usable hours, need at least "
            f"{min_train_hours + n_folds * test_hours}. Download a longer period."
        )

    parts = []
    for fold in range(n_folds):
        start = first_test + fold * test_hours
        train, test = table.iloc[:start], table.iloc[start:start + test_hours]
        model = make_model().fit(train[features], train[TARGET])
        parts.append(pd.DataFrame(
            {
                "fold": fold + 1,
                "actual": test[TARGET],
                "naive_daily": test["price_lag_24h"],
                "naive_weekly": test["price_lag_168h"],
                "gradient_boosting": model.predict(test[features]),
            },
            index=test.index,
        ))
    predictions = pd.concat(parts)

    rows = []
    for name in ["naive_daily", "naive_weekly", "gradient_boosting"]:
        rows.append({
            "model": name,
            "mae": mae(predictions["actual"], predictions[name]),
            "rmse": rmse(predictions["actual"], predictions[name]),
            "n_hours": int(predictions[name].notna().sum()),
        })
    scores = pd.DataFrame(rows).set_index("model")
    return predictions, scores


def feature_importance(table: pd.DataFrame, n_repeats: int = 5, random_state: int = 0) -> pd.Series:
    """Permutation importance on the last week, with a model trained on the rest.

    Shows how much the error grows when one feature is shuffled, i.e. how much
    the model relies on it.
    """
    from sklearn.inspection import permutation_importance

    table = table.dropna(subset=[TARGET, "price_lag_24h", "price_lag_168h"])
    features = [c for c in table.columns if c != TARGET]
    train, test = table.iloc[:-24 * 7], table.iloc[-24 * 7:]
    model = make_model(random_state).fit(train[features], train[TARGET])
    result = permutation_importance(
        model, test[features], test[TARGET], n_repeats=n_repeats,
        random_state=random_state, scoring="neg_mean_absolute_error",
    )
    return pd.Series(result.importances_mean, index=features).sort_values(ascending=False)
