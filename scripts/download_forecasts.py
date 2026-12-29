"""Download DK1 day-ahead wind and solar forecasts and save them as hourly CSV.

Run from the repository root, for example:
    python scripts/download_forecasts.py --start 2025-10-01 --end 2025-12-01
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dk1market.clean import to_hourly_forecasts  # noqa: E402
from dk1market.data import fetch_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="day after the last day, YYYY-MM-DD")
    parser.add_argument("--area", default="DK1", help="price area, e.g. DK1 or DK2")
    args = parser.parse_args()

    raw = fetch_dataset("Forecasts_Hour", args.start, args.end, args.area)
    print(f"Downloaded {len(raw)} records. Columns: {list(raw.columns)}")
    print(f"Forecast types: {sorted(raw['ForecastType'].dropna().unique())}")

    hourly = to_hourly_forecasts(raw)
    print(f"{len(hourly)} hours; missing values per column:")
    print(hourly.isna().sum().to_string())

    out_dir = ROOT / "data"
    out_dir.mkdir(exist_ok=True)
    stem = f"{args.area.lower()}_Forecasts_Hour_{args.start}_{args.end}"
    raw.to_csv(out_dir / f"{stem}_raw.csv", index=False)
    hourly.to_csv(out_dir / f"{stem}_hourly.csv")
    print(f"Saved data/{stem}_raw.csv and data/{stem}_hourly.csv")


if __name__ == "__main__":
    main()
