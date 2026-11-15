"""Evaluate baseline forecasts on an hourly price file.

Run from the repository root, for example:
    python scripts/run_baselines.py data/dk1_DayAheadPrices_2025-10-01_2025-11-01_hourly.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dk1market.baselines import evaluate_baselines  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hourly_csv", help="hourly price file made by download_prices.py")
    args = parser.parse_args()

    prices = pd.read_csv(args.hourly_csv, index_col=0, parse_dates=True).iloc[:, 0]
    print(evaluate_baselines(prices).round(2))


if __name__ == "__main__":
    main()
