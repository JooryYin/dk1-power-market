"""Download data from Energinet's open Energi Data Service API.

API documentation: https://www.energidataservice.dk/guides/api-guides
No API key is needed.
"""

from __future__ import annotations

import json
from typing import Iterable

import pandas as pd
import requests

API_URL = "https://api.energidataservice.dk/dataset/{dataset}"

# Column to sort by in each dataset (the datasets use different time columns)
SORT_COLUMN = {
    "DayAheadPrices": "TimeUTC",
    "Elspotprices": "HourUTC",
    "Forecasts_Hour": "HourUTC",
}


def build_params(
    start: str, end: str, price_area: str | None = None, sort_column: str | None = "TimeUTC"
) -> dict:
    """Build the query parameters for one API request.

    start and end are dates as "YYYY-MM-DD"; end is exclusive.
    """
    params = {"start": start, "end": end, "limit": 0}
    if sort_column is not None:
        params["sort"] = f"{sort_column} ASC"
    if price_area is not None:
        params["filter"] = json.dumps({"PriceArea": [price_area]})
    return params


def records_to_frame(records: Iterable[dict]) -> pd.DataFrame:
    """Turn the list of records returned by the API into a DataFrame."""
    df = pd.DataFrame(list(records))
    if df.empty:
        raise ValueError("The API returned no records for this period.")
    return df


def fetch_dataset(
    dataset: str,
    start: str,
    end: str,
    price_area: str | None = "DK1",
    timeout: int = 60,
) -> pd.DataFrame:
    """Download one dataset (e.g. "DayAheadPrices") for a period.

    Example
    -------
    >>> prices = fetch_dataset("DayAheadPrices", "2025-10-01", "2025-11-01")
    >>> wind_solar = fetch_dataset("Forecasts_Hour", "2025-10-01", "2025-11-01")
    """
    params = build_params(start, end, price_area, SORT_COLUMN.get(dataset))
    response = requests.get(API_URL.format(dataset=dataset), params=params, timeout=timeout)
    response.raise_for_status()
    return records_to_frame(response.json()["records"])
