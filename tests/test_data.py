"""Tests for the download code. They do not use the internet: the API call is
replaced by a fake response, so the tests are fast and always give the same result."""

import json

import pytest

from dk1market import data


def test_build_params_filters_price_area():
    params = data.build_params("2025-10-01", "2025-10-02", "DK1")
    assert params["start"] == "2025-10-01"
    assert params["end"] == "2025-10-02"
    assert json.loads(params["filter"]) == {"PriceArea": ["DK1"]}


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_fetch_dataset_returns_records(monkeypatch):
    payload = {"records": [
        {"TimeUTC": "2025-10-01T00:00:00", "PriceArea": "DK1", "DayAheadPriceEUR": 80.1},
        {"TimeUTC": "2025-10-01T00:15:00", "PriceArea": "DK1", "DayAheadPriceEUR": 79.5},
    ]}
    calls = {}

    def fake_get(url, params, timeout):
        calls["url"] = url
        return FakeResponse(payload)

    monkeypatch.setattr(data.requests, "get", fake_get)
    df = data.fetch_dataset("DayAheadPrices", "2025-10-01", "2025-10-02")
    assert len(df) == 2
    assert calls["url"].endswith("/dataset/DayAheadPrices")


def test_empty_response_raises(monkeypatch):
    monkeypatch.setattr(data.requests, "get", lambda url, params, timeout: FakeResponse({"records": []}))
    with pytest.raises(ValueError, match="no records"):
        data.fetch_dataset("DayAheadPrices", "2025-10-01", "2025-10-02")


def test_each_dataset_sorts_by_its_own_time_column():
    assert data.build_params("2025-10-01", "2025-10-02", "DK1", "HourUTC")["sort"] == "HourUTC ASC"
    assert "sort" not in data.build_params("2025-10-01", "2025-10-02", "DK1", None)
    assert data.SORT_COLUMN["Forecasts_Hour"] == "HourUTC"
