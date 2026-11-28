"""Durable ~24h-before-kickoff wind/weather forecast capture.

The model pipeline ingests Visual Crossing forecasts only on its daily runs, so the
forecast actually available a day before kickoff was never retained. An hourly timer
calls :func:`capture_pregame_weather`; every game whose kickoff falls inside the
capture window (22-26 h ahead) gets one fresh forecast fetch, written once to blob at
``weather/pregame_24h/season=<season>/<game_id>.json``. The blob is the idempotency
marker: an existing snapshot is never refetched or overwritten, so each game keeps the
forecast as it stood ~24 h out. Weather is a model input only; markets are not read.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from gbsv_nfl.canonical.clock import ensure_utc
from gbsv_nfl.canonical.venues import resolve_venue
from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.providers.virtual_crossing import VirtualCrossing, normalize_weather_response

logger = logging.getLogger(__name__)

TARGET_LEAD = timedelta(hours=24)
WINDOW_EARLY = timedelta(hours=22)
WINDOW_LATE = timedelta(hours=26)
BLOB_PREFIX = "weather/pregame_24h"
SOURCE = "virtual_crossing_forecast"


class _Container(Protocol):
    def download_blob(self, name: str) -> bytes | None: ...

    def upload_blob(self, name: str, data: bytes) -> None: ...


class _Fetcher(Protocol):
    def fetch_hourly(
        self, latitude: float, longitude: float, start_utc: datetime, end_utc: datetime
    ) -> Any: ...


def snapshot_blob_name(season: int, game_id: str) -> str:
    return f"{BLOB_PREFIX}/season={season}/{game_id}.json"


def due_games(records: Any, now_utc: datetime) -> list[Any]:
    """Scheduled games whose kickoff is 22-26 h after ``now_utc``."""
    now = ensure_utc(now_utc, "now_utc")
    return [
        record
        for record in records
        if record.game.status == GameStatus.SCHEDULED
        and WINDOW_EARLY <= record.game.scheduled_start_utc - now <= WINDOW_LATE
    ]


def _kickoff_hour(rows: list[dict[str, Any]], kickoff: datetime) -> dict[str, Any] | None:
    if not rows:
        return None
    return min(
        rows,
        key=lambda row: abs(datetime.fromisoformat(row["forecast_for_utc"]) - kickoff),
    )


def build_snapshot(
    record: Any,
    response: Any,
    *,
    venue_id: str,
    captured_at_utc: datetime,
) -> dict[str, Any]:
    kickoff = ensure_utc(record.game.scheduled_start_utc, "scheduled_start_utc")
    raw_ref = getattr(response, "raw_payload_ref", None) or ""
    data = getattr(response, "data", response)
    observations = normalize_weather_response(
        venue_id, data, raw_ref, ingested_at_utc=captured_at_utc
    )
    gusts: dict[int, Any] = {}
    for day in data.get("days", []) if isinstance(data, dict) else []:
        for hour in day.get("hours", []):
            if hour.get("datetimeEpoch") is not None:
                gusts[int(hour["datetimeEpoch"])] = hour.get("windgust")
    hours = [
        {
            "forecast_for_utc": ensure_utc(obs.observed_at_utc, "observed_at_utc").isoformat(),
            "temp_f": obs.temp,
            "wind_mph": obs.wind,
            "wind_gust_mph": gusts.get(int(obs.observed_at_utc.timestamp())),
            "precip_in": obs.precip,
            "conditions": obs.conditions,
        }
        for obs in observations
    ]
    roof = record.venue_observation.roof
    return {
        "schema": "pregame_weather_24h_v1",
        "source": SOURCE,
        "game_id": record.game.game_id,
        "season": record.game.season,
        "week": record.game.week,
        "home_team_id": record.game.home_team_id,
        "away_team_id": record.game.away_team_id,
        "kickoff_utc": kickoff.isoformat(),
        "captured_at_utc": ensure_utc(captured_at_utc, "captured_at_utc").isoformat(),
        "lead_hours": round((kickoff - captured_at_utc).total_seconds() / 3600, 2),
        "venue_id": venue_id,
        "roof": getattr(roof, "value", roof),
        "raw_payload_ref": raw_ref,
        "kickoff_hour": _kickoff_hour(hours, kickoff),
        "hours": hours,
    }


def capture_pregame_weather(
    records: Any,
    *,
    container: _Container,
    fetcher: _Fetcher,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fetch and store one ~T-24h forecast per due game; never overwrite a snapshot."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    summary: dict[str, Any] = {"due": 0, "captured": 0, "already": 0, "skipped": []}
    for record in due_games(records, now):
        summary["due"] += 1
        game = record.game
        name = snapshot_blob_name(game.season, game.game_id)
        try:
            if container.download_blob(name) is not None:
                summary["already"] += 1
                continue
        except Exception as error:  # unreadable marker: refetching is safe, overwrite is not
            logger.warning("pregame weather marker read failed for %s: %s", game.game_id, error)
            summary["skipped"].append({"game_id": game.game_id, "reason": "marker unreadable"})
            continue
        venue = resolve_venue(record.venue_observation.source_venue_id)
        if venue.is_unresolved or venue.latitude is None or venue.longitude is None:
            summary["skipped"].append({"game_id": game.game_id, "reason": "venue unresolved"})
            continue
        kickoff = game.scheduled_start_utc
        try:
            response = fetcher.fetch_hourly(
                venue.latitude,
                venue.longitude,
                kickoff - timedelta(hours=1),
                kickoff + timedelta(hours=4),
            )
            captured_at = datetime.now(UTC) if now_utc is None else now
            snapshot = build_snapshot(
                record, response, venue_id=venue.venue_id, captured_at_utc=captured_at
            )
            container.upload_blob(name, json.dumps(snapshot, indent=2).encode("utf-8"))
            summary["captured"] += 1
        except Exception as error:
            logger.warning("pregame weather capture failed for %s: %s", game.game_id, error)
            summary["skipped"].append({"game_id": game.game_id, "reason": "fetch failed"})
            if "429" in str(error):
                break
    return summary


def make_fetcher(api_key: str, raw_store: Any) -> VirtualCrossing:
    """Fresh fetch: the shared 6 h response cache must not stand in for the T-24h view."""
    return VirtualCrossing(api_key, raw_store, cache_ttl=timedelta(0))
