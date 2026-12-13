import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gbsv_nfl.domain.models import WeatherObservation
from gbsv_nfl.pipeline.board import _to_rows, _weather_input
from gbsv_nfl.pipeline.forecast_weather import (
    SNAPSHOT_NAME,
    ForecastPick,
    load_snapshot,
    pick_forecast,
    write_snapshot,
)
from gbsv_nfl.storage.blob_sync import publishable_blob_names
from gbsv_nfl.storage.weather import WeatherStore

KICK = datetime(2026, 10, 19, 0, 20, tzinfo=UTC)
NOW = datetime(2026, 10, 18, 21, 45, tzinfo=UTC)


def _obs(
    hour: datetime, *, wind: float, temp: float = 50.0, ref: str = "raw/vc"
) -> WeatherObservation:
    return WeatherObservation(
        venue_id="v-gb",
        observed_at_utc=hour,
        ingested_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        temp=temp,
        wind=wind,
        precip=0.0,
        conditions="Clear",
        source_ref=ref,
    )


def _store(tmp_path: Path) -> None:
    store = WeatherStore(tmp_path)
    hour = KICK.replace(minute=0)
    store.persist([_obs(hour, wind=9.0)], ingested_at_utc=NOW - timedelta(hours=20))
    store.persist(
        [
            _obs(hour, wind=13.2, temp=53.8, ref="raw/vc2"),
            _obs(hour + timedelta(hours=1), wind=15.0, ref="raw/vc2"),
        ],
        ingested_at_utc=NOW - timedelta(hours=3),
    )
    # Ingested after the board's as_of: must never be used (leakage guard).
    store.persist([_obs(hour, wind=30.0, ref="raw/vc3")], ingested_at_utc=NOW + timedelta(hours=1))


def test_snapshot_round_trip_and_latest_ingestion_nearest_hour(tmp_path: Path) -> None:
    _store(tmp_path)
    path = write_snapshot(tmp_path, tmp_path / "pipeline" / "2026-10-18", NOW)
    assert path is not None and path.name == SNAPSHOT_NAME
    snapshot = load_snapshot(tmp_path, NOW)
    pick = pick_forecast(snapshot, "v-gb", KICK, NOW)
    assert pick is not None
    assert (pick.temp, pick.wind) == (53.8, 13.2)
    assert pick.forecast_for_utc == KICK.replace(minute=0)


def test_pick_respects_as_of_venue_and_horizon(tmp_path: Path) -> None:
    _store(tmp_path)
    write_snapshot(tmp_path, tmp_path / "pipeline" / "2026-10-18", NOW)
    snapshot = load_snapshot(tmp_path, NOW)
    early = NOW - timedelta(hours=10)
    assert pick_forecast(snapshot, "v-gb", KICK, early) is None  # newer row not yet known
    write_snapshot(tmp_path, tmp_path / "pipeline" / "2026-10-17", early)
    pick = pick_forecast(load_snapshot(tmp_path, early), "v-gb", KICK, early)
    assert pick is not None and pick.wind == 9.0
    assert pick_forecast(snapshot, "v-other", KICK, NOW) is None
    assert pick_forecast(snapshot, None, KICK, NOW) is None
    assert pick_forecast(snapshot, "v-gb", KICK, KICK - timedelta(days=8)) is None
    assert pick_forecast(snapshot, "v-gb", KICK + timedelta(hours=5), NOW) is None
    assert pick_forecast(snapshot, "v-gb", KICK, KICK + timedelta(minutes=1)) is None


def test_missing_store_writes_nothing(tmp_path: Path) -> None:
    assert write_snapshot(tmp_path, tmp_path / "pipeline" / "2026-10-18", NOW) is None
    assert not (tmp_path / "silver").exists()
    assert load_snapshot(tmp_path, NOW) == []


class _FakeBlob:
    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs = blobs

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)


def test_load_snapshot_falls_back_to_blob_and_skips_future(tmp_path: Path) -> None:
    def payload(generated: datetime, wind: float) -> bytes:
        row = {
            "venue_id": "v-gb",
            "observed_at_utc": KICK.replace(minute=0).isoformat(),
            "ingested_at_utc": (generated - timedelta(minutes=5)).isoformat(),
            "temp": 50.0,
            "wind": wind,
        }
        return json.dumps(
            {"generated_at_utc": generated.isoformat(), "observations": [row]}
        ).encode()

    blob = _FakeBlob(
        {
            f"pipeline/2026-10-17/{SNAPSHOT_NAME}": payload(NOW - timedelta(days=1), 7.0),
            f"pipeline/2026-10-18/{SNAPSHOT_NAME}": payload(NOW + timedelta(hours=1), 25.0),
        }
    )
    snapshot = load_snapshot(tmp_path, NOW, blob)
    pick = pick_forecast(snapshot, "v-gb", KICK, NOW)
    assert pick is not None and pick.wind == 7.0


def _record(temp: float | None, wind: float | None) -> Any:
    game = SimpleNamespace(
        game_id="g1",
        season=2026,
        week=6,
        home_team_id="GB",
        away_team_id="DAL",
        scheduled_start_utc=KICK,
    )
    return SimpleNamespace(
        game=game,
        home_score=None,
        away_score=None,
        home_rest=7,
        away_rest=7,
        is_neutral_site=False,
        venue_observation=SimpleNamespace(venue_id="v-gb", roof=None),
        temp=temp,
        wind=wind,
    )


def test_board_rows_prefer_complete_kickoff_forecast() -> None:
    pick = ForecastPick(53.8, 13.2, KICK, NOW)
    blank = _record(None, None)
    (row,) = _to_rows([blank], {"g1": pick})
    assert (row.temp, row.wind) == (53.8, 13.2)
    assert _weather_input(blank, pick)["source"] == "virtual_crossing_forecast"
    (row,) = _to_rows([blank])
    assert (row.temp, row.wind) == (None, None)
    assert _weather_input(blank, None)["source"] is None
    observed = _record(40.0, 3.0)
    (row,) = _to_rows([observed], {"g1": pick})
    assert (row.temp, row.wind) == (53.8, 13.2)
    assert _weather_input(observed, pick)["source"] == "virtual_crossing_forecast"
    incomplete = ForecastPick(None, 13.2, KICK, NOW)
    (row,) = _to_rows([observed], {"g1": incomplete})
    assert (row.temp, row.wind) == (40.0, 3.0)
    assert _weather_input(observed, incomplete)["source"] == "nflverse_schedule"
    (row,) = _to_rows([observed])
    assert (row.temp, row.wind) == (40.0, 3.0)


def test_weather_snapshot_is_publishable(tmp_path: Path) -> None:
    target = tmp_path / "pipeline" / "2026-10-18" / SNAPSHOT_NAME
    target.parent.mkdir(parents=True)
    target.write_text("{}")
    assert f"pipeline/2026-10-18/{SNAPSHOT_NAME}" in publishable_blob_names(tmp_path)
