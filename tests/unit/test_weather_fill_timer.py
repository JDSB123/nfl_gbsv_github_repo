"""The hourly weather timer refreshes stale forecasts itself (no model-pipeline run needed)."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

import function_app
from gbsv_nfl.pipeline import forecast_weather, pregame_weather
from gbsv_nfl.providers import nflverse, virtual_crossing


def test_pregame_weather_timer_fills_and_refreshes_with_a_short_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    settings = SimpleNamespace(
        virtual_crossing_api_key=SecretStr("dummy-key"), gbsv_nfl_data_dir=tmp_path
    )
    monkeypatch.setattr(function_app, "Settings", lambda: settings)
    monkeypatch.setattr(function_app, "open_container", lambda: object())
    schedule = SimpleNamespace(records=["game"])
    monkeypatch.setattr(
        nflverse.NflverseSchedules, "fetch", lambda self, season: schedule, raising=True
    )
    monkeypatch.setattr(pregame_weather, "capture_pregame_weather", lambda *a, **k: {})
    monkeypatch.setattr(pregame_weather, "make_fetcher", lambda *a, **k: object())
    fetchers: list[dict[str, Any]] = []

    class FakeVC:
        def __init__(self, api_key: str, raw_store: Any, **kwargs: Any) -> None:
            fetchers.append(kwargs)

    monkeypatch.setattr(virtual_crossing, "VirtualCrossing", FakeVC)
    calls: list[dict[str, Any]] = []

    def fake_fill(records: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append({"records": records, **kwargs})
        return {"fetched": 0}

    monkeypatch.setattr(forecast_weather, "fill_missing_forecasts", fake_fill)

    function_app.pregame_weather_timer(SimpleNamespace())

    assert len(calls) == 1
    assert calls[0]["records"] == ["game"]
    assert calls[0]["refresh_after"] == forecast_weather.FILL_REFRESH_AFTER
    # The fill's fetcher uses a 1 h cache, shorter than the refresh age, so a refresh
    # always reaches the API instead of replaying the cached forecast it replaces.
    assert fetchers == [{"cache_ttl": timedelta(hours=1)}]
    assert timedelta(hours=1) < forecast_weather.FILL_REFRESH_AFTER
