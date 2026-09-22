from datetime import UTC, datetime
from pathlib import Path

import pytest

from gbsv_nfl.domain.models import WeatherObservation
from gbsv_nfl.storage.weather import WeatherStore


def _row(hour: int, *, temp: float, source_ref: str = "raw/a") -> WeatherObservation:
    return WeatherObservation(
        venue_id="nfl-venue-1",
        observed_at_utc=datetime(2026, 9, 21, hour, tzinfo=UTC),
        ingested_at_utc=datetime(2026, 9, 20, tzinfo=UTC),
        temp=temp,
        wind=5.0,
        precip=0.0,
        conditions="Clear",
        source_ref=source_ref,
    )


def test_weather_store_dedupes_on_venue_hour_and_source(tmp_path: Path) -> None:
    store = WeatherStore(tmp_path)
    first = store.persist(
        [_row(1, temp=60.0), _row(2, temp=61.0)], ingested_at_utc=datetime.now(UTC)
    )
    assert (first.inserted_count, first.duplicate_count) == (2, 0)

    again = store.persist([_row(1, temp=60.0)], ingested_at_utc=datetime.now(UTC))
    assert (again.inserted_count, again.duplicate_count) == (0, 1)
    assert len(store.all()) == 2


def test_weather_store_keeps_refetch_provenance_and_orders_latest_first(tmp_path: Path) -> None:
    store = WeatherStore(tmp_path)
    store.persist(
        [_row(1, temp=60.0, source_ref="raw/a")], ingested_at_utc=datetime(2026, 9, 20, tzinfo=UTC)
    )
    store.persist(
        [_row(1, temp=63.0, source_ref="raw/b")], ingested_at_utc=datetime(2026, 9, 21, tzinfo=UTC)
    )

    rows = store.all()
    assert [r.temp for r in rows] == [63.0, 60.0]  # both kept; latest ingestion first
    assert {r.source_ref for r in rows} == {"raw/a", "raw/b"}


def test_weather_store_rejects_naive_timestamps(tmp_path: Path) -> None:
    store = WeatherStore(tmp_path)
    with pytest.raises(ValueError, match="timezone-aware"):
        store.persist([_row(1, temp=60.0)], ingested_at_utc=datetime(2026, 9, 21))
