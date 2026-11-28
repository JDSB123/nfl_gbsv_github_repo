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

from gbsv_nfl.canonical.clock import ensure_utc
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
    source_ref: str | None = None  # raw provider payload this hour was normalized from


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
    now = ensure_utc(now, "now")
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
        observed = ensure_utc(obs.observed_at_utc, "observed_at_utc")
        if obs.ingested_at_utc > now or observed < now - KEEP_PAST:
            continue
        key = (obs.venue_id, observed)
        cur = latest.get(key)
        if cur is None or obs.ingested_at_utc > cur.ingested_at_utc:
            latest[key] = obs
    rows = [
        {
            "venue_id": o.venue_id,
            "observed_at_utc": ensure_utc(o.observed_at_utc, "observed_at_utc").isoformat(),
            "ingested_at_utc": o.ingested_at_utc.isoformat(),
            "temp": o.temp,
            "wind": o.wind,
            **({"source_ref": o.source_ref} if getattr(o, "source_ref", None) else {}),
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
            source_ref=r.get("source_ref") if isinstance(r.get("source_ref"), str) else None,
        )
        for r in data.get("observations", [])
    ]
    return _utc(data["generated_at_utc"]), obs


def load_snapshot(data_dir: Path, now: datetime, container: _Blob | None = None) -> list[_Obs]:
    """Merge eligible local/blob snapshots, keeping the newest ingestion per venue/hour."""
    now = ensure_utc(now, "now")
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
        try:
            payload = container.download_blob(FILL_BLOB)
            if payload is not None:
                found.append(_parse(payload))
        except Exception as error:
            logger.warning("weather fill blob unavailable: %s", error)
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


# Rolling blob for forecasts captured between model-pipeline runs (hourly fill).
FILL_BLOB = "weather/forecast_fill/latest.json"
FILL_MAX_FETCHES = 16  # one NFL week of games; a game is fetched only until covered
# Re-fetch a usable forecast once it is older than this. Same rule the model pipeline's
# weather stage applies (model_pipeline.WEATHER_FRESH_AGE is this constant), so retiring it does
# not freeze forecasts at their first capture.
FILL_REFRESH_AFTER = timedelta(hours=6)
FILL_MAX_REFRESHES = 4  # per run; missing forecasts are always fetched first


class _FillContainer(_Blob, Protocol):
    def upload_blob(self, name: str, data: bytes) -> None: ...


class _Fetcher(Protocol):
    def fetch_hourly(
        self, latitude: float, longitude: float, start_utc: datetime, end_utc: datetime
    ) -> Any: ...


def _usable(pick: ForecastPick | None) -> bool:
    return pick is not None and pick.temp is not None and pick.wind is not None


def fill_missing_forecasts(
    records: Any,
    *,
    data_dir: Path,
    container: _FillContainer,
    fetcher: _Fetcher,
    now_utc: datetime | None = None,
    max_fetches: int = FILL_MAX_FETCHES,
    refresh_after: timedelta | None = None,
    max_refreshes: int = FILL_MAX_REFRESHES,
) -> dict[str, Any]:
    """Fetch a forecast for each outdoor game inside ``MAX_LEAD`` that has none, then
    (with ``refresh_after``) re-fetch the stalest usable ones.

    Forecasts were only captured inside model-pipeline windows, so a game entering
    the 7-day window stayed WEATHER_DATA_QUALITY_BLOCK until the next daily or
    kickoff run (2026-11-16: the Nov 22 slate). Games with no usable forecast are
    fetched first, nearest kickoff first, up to ``max_fetches``. With ``refresh_after``,
    games whose usable forecast was ingested more than that long ago are then
    re-fetched, nearest kickoff first, up to ``max_refreshes`` (and still within
    ``max_fetches``). Without it nothing is ever refreshed. Results merge into
    ``FILL_BLOB``, which ``load_snapshot`` reads; the newest ingestion per venue/hour
    wins, and nothing ingested after ``now`` is ever used.
    """
    from gbsv_nfl.canonical.venues import pregame_roof_value, resolve_venue
    from gbsv_nfl.domain.models import GameStatus
    from gbsv_nfl.providers.virtual_crossing import normalize_weather_response

    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    existing = load_snapshot(data_dir, now, container)
    summary: dict[str, Any] = {
        "candidates": 0, "covered": 0, "fetched": 0, "refreshed": 0, "attempts": 0,
        "skipped": [],
    }
    new_rows: list[_Obs] = []
    stale: list[tuple[Any, Any]] = []  # (record, venue) with a usable but old forecast
    rate_limited = False
    refresh_attempts = 0

    def fetch(record: Any, venue: Any, *, refresh: bool) -> bool:
        """Fetch one game's kickoff window into ``new_rows``; False on failure.

        Every call counts as an attempt against the caps, success or not. A stale-cache
        response (served by the provider after exhausting 429 retries) is old data: it is
        rejected and stops the run, so it is never stamped with a new ingestion time. On a
        refresh, an hour without both temp and wind is dropped so it cannot replace a usable
        observation of that hour.
        """
        nonlocal rate_limited
        summary["attempts"] += 1
        game = record.game
        kickoff = game.scheduled_start_utc
        try:
            response = fetcher.fetch_hourly(
                venue.latitude, venue.longitude,
                kickoff - timedelta(hours=1), kickoff + timedelta(hours=4),
            )
        except Exception as error:
            summary["skipped"].append({"game_id": game.game_id, "reason": "fetch failed"})
            logger.warning("Weather fill fetch failed for %s: %s", game.game_id, error)
            rate_limited = "429" in str(error)
            return False
        quota = getattr(response, "quota", None)
        if isinstance(quota, dict) and quota.get("cache") == "stale":
            summary["skipped"].append({"game_id": game.game_id, "reason": "stale cache (429)"})
            rate_limited = True
            return False
        ingested = datetime.now(UTC) if now_utc is None else now
        raw_ref = getattr(response, "raw_payload_ref", None) or ""
        for hour in normalize_weather_response(
            venue.venue_id,
            getattr(response, "data", response),
            raw_ref,
            ingested_at_utc=ingested,
        ):
            if refresh and (hour.temp is None or hour.wind is None):
                continue
            new_rows.append(
                _Obs(venue.venue_id, ensure_utc(hour.observed_at_utc, "observed_at_utc"), ingested,
                     hour.temp, hour.wind, getattr(hour, "source_ref", None) or raw_ref or None)
            )
        return True

    for record in sorted(
        (
            r
            for r in records
            if r.game.status == GameStatus.SCHEDULED
            and now < r.game.scheduled_start_utc <= now + MAX_LEAD
        ),
        key=lambda r: r.game.scheduled_start_utc,
    ):
        roof = pregame_roof_value(
            record.venue_observation.roof,
            getattr(record.venue_observation, "source_venue_id", None),
        )
        if str(roof or "").strip().lower() in {"dome", "closed"}:
            continue
        summary["candidates"] += 1
        game = record.game
        venue = resolve_venue(record.venue_observation.source_venue_id)
        if venue.is_unresolved or venue.latitude is None or venue.longitude is None:
            summary["skipped"].append({"game_id": game.game_id, "reason": "no coordinates"})
            continue
        kickoff = game.scheduled_start_utc
        pick = pick_forecast(existing + new_rows, venue.venue_id, kickoff, now)
        if _usable(pick):
            summary["covered"] += 1
            if (
                refresh_after is not None
                and pick is not None
                and now - pick.ingested_at_utc > refresh_after
            ):
                stale.append((record, venue))
            continue
        if rate_limited or summary["attempts"] >= max_fetches:
            reason = "rate limited" if rate_limited else "fetch cap"
            summary["skipped"].append({"game_id": game.game_id, "reason": reason})
            continue
        if fetch(record, venue, refresh=False):
            summary["fetched"] += 1
    for record, venue in stale:
        game_id = record.game.game_id
        if rate_limited:
            skip_reason: str | None = "rate limited"
        elif summary["attempts"] >= max_fetches:
            skip_reason = "fetch cap"
        elif refresh_attempts >= max_refreshes:
            skip_reason = "refresh cap"
        else:
            skip_reason = None
        if skip_reason is not None:
            summary["skipped"].append({"game_id": game_id, "reason": skip_reason})
            continue
        refresh_attempts += 1
        if fetch(record, venue, refresh=True):
            summary["fetched"] += 1
            summary["refreshed"] += 1
    if new_rows:
        prior: list[_Obs] = []
        try:
            payload = container.download_blob(FILL_BLOB)
        except Exception as error:
            # A transient read failure must not overwrite the blob with only this run's
            # rows (that would drop every other stored forecast). Skip; the next run
            # re-fetches what is still missing or stale.
            logger.warning("weather fill blob read failed; not overwriting: %s", error)
            summary["skipped"].append({"reason": "fill blob read failed; not overwritten"})
            return summary
        try:
            if payload:
                prior = _parse(payload)[1]
        except (ValueError, KeyError, TypeError) as error:
            logger.warning("weather fill blob unparseable; rewriting: %s", error)
        stamp = datetime.now(UTC) if now_utc is None else now
        latest: dict[tuple[str, datetime], _Obs] = {}
        for row in [*prior, *new_rows]:
            if row.observed_at_utc < now - KEEP_PAST or row.ingested_at_utc > stamp:
                continue
            key = (row.venue_id, row.observed_at_utc)
            if key not in latest or row.ingested_at_utc > latest[key].ingested_at_utc:
                latest[key] = row
        rows = [
            {
                "venue_id": o.venue_id,
                "observed_at_utc": o.observed_at_utc.isoformat(),
                "ingested_at_utc": o.ingested_at_utc.isoformat(),
                "temp": o.temp,
                "wind": o.wind,
                **({"source_ref": o.source_ref} if o.source_ref else {}),
            }
            for _, o in sorted(latest.items())
        ]
        container.upload_blob(
            FILL_BLOB,
            json.dumps(
                {"generated_at_utc": stamp.isoformat(), "source": SOURCE, "observations": rows}
            ).encode(),
        )
        summary["rows_written"] = len(rows)
    return summary
