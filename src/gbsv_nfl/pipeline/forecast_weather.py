"""Pre-kickoff forecast weather for the stats-only board model.

Forecast snapshots may contain only the venues known to an individual worker.
Merge eligible snapshots by venue/hour so a newer partial snapshot does not erase
previously captured forecasts. Preserve the pre-event ingestion and kickoff rules.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from gbsv_nfl.storage.weather import WeatherStore

logger = logging.getLogger(__name__)

SNAPSHOT_NAME = "weather_forecast.json"
SOURCE = "virtual_crossing_forecast"
MAX_LEAD = timedelta(days=7)
MAX_HOUR_GAP = timedelta(hours=1)
KEEP_PAST = timedelta(hours=6)
BLOB_LOOKBACK_DAYS = 3


class _Blob(Protocol):
    def download_blob(self, name: str) -> bytes | None: ...


@dataclass(frozen=True, slots=True)
class ForecastPick:
    temp: float | None
    wind: float | None
    forecast_for_utc: datetime
    ingested_at_utc: datetime

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": SOURCE,
            "temp": self.temp,
            "wind": self.wind,
            "forecast_for_utc": self.forecast_for_utc.isoformat(),
            "ingested_at_utc": self.ingested_at_utc.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class _Obs:
    venue_id: str
    observed_at_utc: datetime
    ingested_at_utc: datetime
    temp: float | None
    wind: float | None


def _utc(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError(f"timestamp must be timezone-aware: {text}")
    return value.astimezone(UTC)


def write_snapshot(
    data_dir: Path,
    pipeline_dir: Path,
    now: datetime,
    carry: Iterable[_Obs] = (),
) -> Path | None:
    """Write upcoming venue/hour forecasts ingested at or before ``now``.

    The output is a per-day blob shared by every worker. A worker's local store
    only holds the venues it fetched itself, so writing it alone erased forecasts
    a different worker captured earlier the same day (2026-11-16: the 02:00Z run
    kept 1 venue and dropped the ten Nov 22 venues fetched at 00:07Z, leaving
    those games WEATHER_DATA_QUALITY_BLOCK). Merge ``carry`` (the coverage that
    run loaded) and any snapshot already at the target path, keeping the newest
    ingestion per venue/hour.
    """
    store = WeatherStore(data_dir)
    now = now.astimezone(UTC)
    sources: list[Any] = list(carry)
    target = pipeline_dir / SNAPSHOT_NAME
    if target.exists():
        try:
            generated, prior = _parse(target.read_bytes())
            if generated <= now:
                sources.extend(prior)
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning("unreadable weather snapshot %s: %s", target, error)
    if store.path.exists():
        sources.extend(store.all())
    if not sources:
        return None
    latest: dict[tuple[str, datetime], Any] = {}
    for obs in sources:
        observed = obs.observed_at_utc.astimezone(UTC)
        if obs.ingested_at_utc > now or observed < now - KEEP_PAST:
            continue
        key = (obs.venue_id, observed)
        cur = latest.get(key)
        if cur is None or obs.ingested_at_utc > cur.ingested_at_utc:
            latest[key] = obs
    rows = [
        {
            "venue_id": o.venue_id,
            "observed_at_utc": o.observed_at_utc.astimezone(UTC).isoformat(),
            "ingested_at_utc": o.ingested_at_utc.isoformat(),
            "temp": o.temp,
            "wind": o.wind,
        }
        for _, o in sorted(latest.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    path = target
    path.write_text(
        json.dumps({"generated_at_utc": now.isoformat(), "source": SOURCE, "observations": rows})
    )
    return path


def _parse(payload: bytes) -> tuple[datetime, list[_Obs]]:
    data = json.loads(payload)
    obs = [
        _Obs(
            venue_id=str(r["venue_id"]),
            observed_at_utc=_utc(r["observed_at_utc"]),
            ingested_at_utc=_utc(r["ingested_at_utc"]),
            temp=None if r.get("temp") is None else float(r["temp"]),
            wind=None if r.get("wind") is None else float(r["wind"]),
        )
        for r in data.get("observations", [])
    ]
    return _utc(data["generated_at_utc"]), obs


def load_snapshot(data_dir: Path, now: datetime, container: _Blob | None = None) -> list[_Obs]:
    """Merge eligible local/blob snapshots, keeping the newest ingestion per venue/hour."""
    now = now.astimezone(UTC)
    found: list[tuple[datetime, list[_Obs]]] = []
    for path in sorted((data_dir / "pipeline").glob(f"*/{SNAPSHOT_NAME}")):
        try:
            found.append(_parse(path.read_bytes()))
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning("unreadable weather snapshot %s: %s", path, error)
    if container is not None:
        for back in range(BLOB_LOOKBACK_DAYS + 1):
            day = (now - timedelta(days=back)).date().isoformat()
            try:
                payload = container.download_blob(f"pipeline/{day}/{SNAPSHOT_NAME}")
            except Exception as error:
                logger.warning("weather snapshot blob read failed for %s: %s", day, error)
                continue
            if payload is None:
                continue
            try:
                found.append(_parse(payload))
            except (ValueError, KeyError, TypeError) as error:
                logger.warning("unreadable weather snapshot blob %s: %s", day, error)
    latest: dict[tuple[str, datetime], tuple[datetime, _Obs]] = {}
    for generated, observations in found:
        if generated > now:
            continue
        for obs in observations:
            if obs.ingested_at_utc > now:
                continue
            key = (obs.venue_id, obs.observed_at_utc)
            previous = latest.get(key)
            if previous is None or (obs.ingested_at_utc, generated) > (
                previous[1].ingested_at_utc, previous[0]
            ):
                latest[key] = (generated, obs)
    return [value[1] for _, value in sorted(latest.items())]


def pick_forecast(
    observations: list[_Obs], venue_id: str | None, kickoff: datetime, as_of: datetime
) -> ForecastPick | None:
    """Latest ingestion at or before ``as_of``, then the hour nearest kickoff."""
    if not venue_id or kickoff - as_of > MAX_LEAD or kickoff <= as_of:
        return None
    cands = [
        o
        for o in observations
        if o.venue_id == venue_id
        and o.ingested_at_utc <= as_of
        and abs(o.observed_at_utc - kickoff) <= MAX_HOUR_GAP
    ]
    if not cands:
        return None
    best = max(
        cands,
        key=lambda o: (o.ingested_at_utc, -abs((o.observed_at_utc - kickoff).total_seconds())),
    )
    return ForecastPick(best.temp, best.wind, best.observed_at_utc, best.ingested_at_utc)
