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
| Day-ahead wind and solar forecasts as model inputs | ✅ |
| Machine learning model (gradient boosting) with rolling-origin backtesting | ✅ |
| Exploratory analysis: wind share vs. price, negative prices | ⏳ planned |
| Consumption forecasts as an extra input | ⏳ planned |

## Quick start

```bash
pip install -r requirements.txt

# 1. download DK1 prices (end date is exclusive)
python scripts/download_prices.py --start 2025-10-01 --end 2025-11-01

# 2. evaluate the baseline forecasts
python scripts/run_baselines.py data/dk1_DayAheadPrices_2025-10-01_2025-11-01_hourly.csv

# 3. download day-ahead wind and solar forecasts for the same period
python scripts/download_forecasts.py --start 2025-10-01 --end 2025-12-01

# 4. backtest the model against the baselines (needs about 6+ weeks of data)
python scripts/run_backtest.py data/dk1_DayAheadPrices_2025-10-01_2025-12-01_hourly.csv \
    --forecasts data/dk1_Forecasts_Hour_2025-10-01_2025-12-01_hourly.csv

# 5. run the tests
pytest
```

## How the model works

The DK1 day-ahead auction closes at noon the day before delivery, so the model only uses
information that is known at that moment:

| Feature | Why |
|---|---|
| Hour, weekday, weekend, month (Danish local time) | Demand follows the Danish daily and weekly rhythm |
| Price at the same hour 1, 2 and 7 days earlier; yesterday's mean price | Prices are persistent; yesterday's prices are known before the auction |
| Day-ahead forecasts of offshore wind, onshore wind and solar | High wind and solar production push prices down, sometimes below zero |

The model is a gradient-boosted tree regressor (scikit-learn `HistGradientBoostingRegressor`),
which handles missing values and non-linear effects such as prices dropping sharply in very
windy hours.

**Rolling-origin backtest.** For each of the last *n* weeks, the model is trained only on
data before that week and then predicts the whole week. Its errors (MAE, RMSE) are compared
with the naive baselines on exactly the same hours. Permutation importance shows which
features the model relies on most.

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
  features.py    calendar, lagged-price and wind/solar features (no look-ahead)
  model.py       gradient-boosting model, rolling-origin backtest, feature importance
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
- **No look-ahead.** Features only use information available when the day-ahead auction closes; tests check that lags only use past prices and that training data always comes before the test week.
- **Day-ahead forecasts, not actual production.** Using measured wind production would leak information the market did not have at auction time.
- **Tests do not call the internet.** The API is replaced by a fake response, so tests are fast and reproducible.

## Data source

Energinet, Energi Data Service: datasets `DayAheadPrices`, `Elspotprices` and `Forecasts_Hour`. No API key is needed.

## Author

Jingru (Joory) Yin

## License

MIT
