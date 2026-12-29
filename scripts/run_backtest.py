"""Backtest the machine-learning model against the naive baselines.

Run from the repository root, for example:
    python scripts/run_backtest.py data/dk1_DayAheadPrices_2025-10-01_2025-12-01_hourly.csv \
        --forecasts data/dk1_Forecasts_Hour_2025-10-01_2025-12-01_hourly.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dk1market.features import build_features  # noqa: E402
from dk1market.model import backtest, feature_importance  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices_csv", help="hourly price file made by download_prices.py")
    parser.add_argument("--forecasts", help="hourly forecast file made by download_forecasts.py")
    parser.add_argument("--folds", type=int, default=4, help="number of test weeks")
    args = parser.parse_args()

    prices = pd.read_csv(args.prices_csv, index_col=0, parse_dates=True).iloc[:, 0]
    forecasts = None
    if args.forecasts:
        forecasts = pd.read_csv(args.forecasts, index_col=0, parse_dates=True)

    table = build_features(prices, forecasts)
    predictions, scores = backtest(table, n_folds=args.folds)
    print("Backtest over the last", args.folds, "weeks (lower is better):")
    print(scores.round(2))

    print("\nMost important features (increase in MAE when shuffled, EUR/MWh):")
    print(feature_importance(table).head(8).round(2).to_string())

    out = ROOT / "data" / "backtest_predictions.csv"
    predictions.to_csv(out)
    print(f"\nSaved hourly predictions to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
