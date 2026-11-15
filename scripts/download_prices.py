"""Download DK1 day-ahead prices and save raw and hourly CSV files.

Run from the repository root, for example:
    python scripts/download_prices.py --start 2025-10-01 --end 2025-11-01
    python scripts/download_prices.py --dataset Elspotprices --start 2024-01-01 --end 2025-01-01
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dk1market.clean import missing_hours, to_hourly_prices  # noqa: E402
from dk1market.data import fetch_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="DayAheadPrices",
                        help="DayAheadPrices (newer, 15-min) or Elspotprices (older, hourly)")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="day after the last day, YYYY-MM-DD")
    parser.add_argument("--area", default="DK1", help="price area, e.g. DK1 or DK2")
    args = parser.parse_args()

    raw = fetch_dataset(args.dataset, args.start, args.end, args.area)
    print(f"Downloaded {len(raw)} records. Columns: {list(raw.columns)}")

    hourly = to_hourly_prices(raw)
    gaps = missing_hours(hourly)
    print(f"{len(hourly)} hours, {len(gaps)} missing, "
          f"price range {hourly.min():.1f} to {hourly.max():.1f} EUR/MWh")

    out_dir = ROOT / "data"
    out_dir.mkdir(exist_ok=True)
    stem = f"{args.area.lower()}_{args.dataset}_{args.start}_{args.end}"
    raw.to_csv(out_dir / f"{stem}_raw.csv", index=False)
    hourly.to_csv(out_dir / f"{stem}_hourly.csv")
    print(f"Saved data/{stem}_raw.csv and data/{stem}_hourly.csv")


if __name__ == "__main__":
    main()
