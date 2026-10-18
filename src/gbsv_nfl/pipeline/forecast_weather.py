"""Pre-kickoff forecast weather for the stats-only board model (stats_ensemble_v5_joint).

The board's stats model used to read ``temp``/``wind`` from the nflverse schedule. nflverse
fills those fields only after a game is played, so every upcoming game reached the joint
model with no weather: wind=0, cold=0. The Visual Crossing forecast that the baseline
pipeline already ingests (``WeatherStore``) never reached it.

After each model pipeline run, the timer writes a small venue/hour forecast snapshot to
``pipeline/<date>/weather_forecast.json``, which is published to the hydration blob. The
board then picks the forecast for each upcoming game using the baseline builder's rule:
the latest ingestion at or before ``as_of``, then the hour nearest kickoff. Two extra
guards apply: the forecast hour must be within 1 h of kickoff, and kickoff must be within
7 days of ``as_of``. Weather is a model input only; market lines are never read here.
"""

from __future__ import annotations

import json
import logging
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


def write_snapshot(data_dir: Path, pipeline_dir: Path, now: datetime) -> Path | None:
    """Write upcoming venue/hour forecasts (ingested at or before ``now``) beside the run."""
    store = WeatherStore(data_dir)
    if not store.path.exists():
        return None
    now = now.astimezone(UTC)
    latest: dict[tuple[str, datetime], Any] = {}
    for obs in store.all():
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
    path = pipeline_dir / SNAPSHOT_NAME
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
    """Newest snapshot generated at or before ``now``: local pipeline dirs, then blob."""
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
            except Exception as error:  # blob is optional; board must still render
                logger.warning("weather snapshot blob read failed for %s: %s", day, error)
                continue
            if payload is None:
                continue
            try:
                found.append(_parse(payload))
            except (ValueError, KeyError, TypeError) as error:
                logger.warning("unreadable weather snapshot blob %s: %s", day, error)
    usable = [f for f in found if f[0] <= now]
    return max(usable, key=lambda f: f[0])[1] if usable else []


def pick_forecast(
    observations: list[_Obs], venue_id: str | None, kickoff: datetime, as_of: datetime
) -> ForecastPick | None:
    """Latest ingestion at or before ``as_of``, then the hour nearest kickoff (builder rule)."""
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
