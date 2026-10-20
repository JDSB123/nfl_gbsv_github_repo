"""~T-24h weather capture is fetched once per game and stored durably."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.pipeline.pregame_weather import (
    capture_pregame_weather,
    due_games,
    snapshot_blob_name,
)

NOW = datetime(2026, 10, 24, 17, 25, tzinfo=UTC)


@dataclass
class _Game:
    game_id: str
    scheduled_start_utc: datetime
    status: GameStatus = GameStatus.SCHEDULED
    season: int = 2026
    week: int = 8
    home_team_id: str = "KC"
    away_team_id: str = "BUF"


@dataclass
class _Venue:
    source_venue_id: str = "KAN00"
    roof: Any = "outdoors"


@dataclass
class _Record:
    game: _Game
    venue_observation: _Venue


class _Container:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data


@dataclass
class _Response:
    data: dict[str, Any]
    raw_payload_ref: str = "raw/virtual_crossing/test.json"


class _Fetcher:
    def __init__(self) -> None:
        self.calls = 0

    def fetch_hourly(self, lat: float, lon: float, start: datetime, end: datetime) -> _Response:
        self.calls += 1
        hours = [
            {
                "datetimeEpoch": int((start + timedelta(hours=h)).timestamp()),
                "temp": 50.0 + h,
                "windspeed": 10.0 + h,
                "windgust": 20.0 + h,
                "precip": 0.0,
                "conditions": "Clear",
            }
            for h in range(6)
        ]
        return _Response({"days": [{"hours": hours}]})


def _rec(game_id: str, lead_hours: float, **kw: Any) -> _Record:
    return _Record(_Game(game_id, NOW + timedelta(hours=lead_hours), **kw), _Venue())


def test_due_games_window_is_22_to_26_hours() -> None:
    records = [
        _rec("a", 21.9),
        _rec("b", 22),
        _rec("c", 24),
        _rec("d", 26),
        _rec("e", 26.1),
        _rec("f", 24, status=GameStatus.FINAL),
    ]
    assert [r.game.game_id for r in due_games(records, NOW)] == ["b", "c", "d"]


def test_capture_stores_kickoff_wind_once(monkeypatch: Any) -> None:
    container, fetcher = _Container(), _Fetcher()
    records = [_rec("g1", 24)]
    first = capture_pregame_weather(records, container=container, fetcher=fetcher, now_utc=NOW)
    assert first["captured"] == 1
    snap = json.loads(container.blobs[snapshot_blob_name(2026, "g1")])
    assert snap["lead_hours"] == 24.0
    assert snap["kickoff_hour"]["wind_mph"] == 11.0  # fetch starts 1h before kickoff
    assert snap["kickoff_hour"]["wind_gust_mph"] == 21.0
    assert len(snap["hours"]) == 6
    second = capture_pregame_weather(
        records, container=container, fetcher=fetcher, now_utc=NOW + timedelta(hours=1)
    )
    assert second["already"] == 1 and fetcher.calls == 1
