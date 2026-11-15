# dk1-power-market

![tests](https://github.com/JooryYin/dk1-power-market/actions/workflows/tests.yml/badge.svg)

Analysis and forecasting of **DK1 day-ahead electricity prices** (West Denmark) using open data from Energinet's [Energi Data Service](https://www.energidataservice.dk/).

DK1 has one of the highest shares of wind power in Europe, so its prices swing strongly with the weather, including frequent negative prices. This project builds a clean, tested pipeline from the public API to forecasts, starting with simple baselines that any model has to beat.

## Status

| Step | Status |
|---|---|
| Download prices from the Energi Data Service API | ✅ |
| Clean to an hourly series (handles 15-minute prices since autumn 2025, duplicates, gaps) | ✅ |
| Baseline forecasts (same hour yesterday / last week) and error metrics | ✅ |
| Add wind and solar production, consumption | ⏳ planned |
| Exploratory analysis: wind share vs. price, negative prices | ⏳ planned |
| Machine learning model with rolling-origin backtesting | ⏳ planned |

## Quick start

```bash
pip install -r requirements.txt

# 1. download DK1 prices (end date is exclusive)
python scripts/download_prices.py --start 2025-10-01 --end 2025-11-01

# 2. evaluate the baseline forecasts
python scripts/run_baselines.py data/dk1_DayAheadPrices_2025-10-01_2025-11-01_hourly.csv

# 3. run the tests
pytest
```

For older hourly data, use the previous dataset:

```bash
python scripts/download_prices.py --dataset Elspotprices --start 2024-01-01 --end 2025-01-01
```

## Project structure

```
src/dk1market/
  data.py        download data from the Energi Data Service API
  clean.py       convert raw records to an hourly UTC price series
  baselines.py   baseline forecasts and error metrics (MAE, RMSE)
scripts/         command-line scripts for downloading and evaluating
tests/           pytest tests (run automatically on every push)
data/            downloaded data (not stored in Git)
```

## Design choices

- **All times in UTC.** Danish local time has daylight-saving shifts that create duplicate and missing hours; UTC avoids that.
- **15-minute prices are averaged to hours**, so data before and after the 2025 market change can be compared.
- **Negative prices are kept.** They are real market outcomes, not errors.
- **Baselines are compared on the same hours**, so their errors are directly comparable.
- **The API's start/end dates are Danish local time.** Downloading "October" gives data from 30 Sep 22:00 UTC; the clock change on 26 Oct 2025 makes October 745 hours long.
- **Tests do not call the internet.** The API is replaced by a fake response, so tests are fast and reproducible.

## Data source

Energinet, Energi Data Service: datasets `DayAheadPrices` and `Elspotprices`. No API key is needed.

## Author

Jingru (Joory) Yin

## License

MIT
