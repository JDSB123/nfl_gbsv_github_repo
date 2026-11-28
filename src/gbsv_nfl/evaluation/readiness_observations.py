"""Exact readiness counts without materializing an entire SQL quote window.

SQL reduces normalized observations to event/book/date/cell counts at the source.
The portable path consumes observations once. Neither path truncates games, drops
live quotes, changes freshness bounds, or substitutes a cached readiness verdict.
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Generator, Iterable
from contextlib import closing
from datetime import UTC, date, datetime
from typing import Any

from gbsv_nfl.canonical.clock import parse_utc
from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.evaluation.coverage import (
    EventBookCoverageReport,
    EventBookCoverageRow,
    FreshnessReport,
)
from gbsv_nfl.storage.observation_store import ObservationStoreProtocol
from gbsv_nfl.storage.sql_observations import SqlObservationStore

logger = logging.getLogger(__name__)

# game, provider, book, UTC date, segment, market, count, latest provider timestamp
_Group = tuple[str, str, str, date, Segment, Market, int, datetime]


def _summary(
    rows: Iterable[_Group], *, provider: str, date_str: str
) -> tuple[FreshnessReport, tuple[EventBookCoverageReport, ...]]:
    counts: dict[tuple[str, str, str, date], Counter[tuple[Segment, Market]]] = {}
    total = 0
    games: set[str] = set()
    latest: datetime | None = None
    for game, source, book, day, segment, market, count, timestamp in rows:
        if not game or not source or not book or count <= 0 or timestamp.utcoffset() is None:
            raise ValueError("Invalid observation summary identity, count, or timestamp")
        if timestamp.astimezone(UTC).date() != day:
            raise ValueError("Observation summary date is not the UTC provider date")
        key = (game, source, book, day)
        counts.setdefault(key, Counter())[(segment, market)] += count
        total += count
        games.add(game)
        if latest is None or timestamp > latest:
            latest = timestamp
    coverage = tuple(
        EventBookCoverageReport(
            game_id=game,
            provider=source,
            bookmaker=book,
            provider_timestamp_date=day,
            quoted_cell_count=sum(count > 0 for count in cells.values()),
            rows=tuple(
                EventBookCoverageRow(cell.segment, cell.market, cells[(cell.segment, cell.market)])
                for cell in EXPECTED_CELLS
            ),
        )
        for (game, source, book, day), cells in sorted(counts.items())
    )
    distribution = Counter(row.quoted_cell_count for row in coverage)
    return (
        FreshnessReport(
            last_observation_utc=latest.isoformat() if latest else None,
            observation_count=total,
            games_covered=len(games),
            quoted_cell_count_distribution=dict(sorted(distribution.items())),
            provider=provider,
            date=date_str,
        ),
        coverage,
    )


_GROUP_SELECT = (
    "SELECT game_id, provider, bookmaker, "
    "CONVERT(char(10), provider_time, 23), segment, market, COUNT_BIG(*), "
    "CONVERT(varchar(40), MAX(provider_time), 127) "
    "FROM selected GROUP BY game_id, provider, bookmaker, "
    "CONVERT(char(10), provider_time, 23), segment, market"
)


def _json_normalized(where: str) -> str:
    timestamp = "TRY_CONVERT(datetimeoffset(7), JSON_VALUE(observation_json, "
    timestamp += "'$.provider_timestamp_utc'), 127)"
    expressions = [
        f"JSON_VALUE(observation_json, '$.{field}') AS {field}"
        for field in ("game_id", "provider", "bookmaker", "segment", "market")
    ]
    return (
        "SELECT "
        + ", ".join(expressions)
        + f", SWITCHOFFSET({timestamp}, '+00:00') AS provider_time "
        f"FROM odds_observations WHERE {where}"
    )


_IN_WINDOW = (
    "(provider_time >= CONVERT(datetimeoffset(7), ?, 127) "
    "AND provider_time <= CONVERT(datetimeoffset(7), ?, 127)) OR provider_time IS NULL"
)


def _json_readiness_sql(start: datetime, end: datetime) -> tuple[str, tuple[str, ...]]:
    """Canonical JSON read of every row on the window's UTC dates (pre-migration)."""
    sql = (
        "WITH normalized AS ("
        + _json_normalized("provider_timestamp_date >= ? AND provider_timestamp_date <= ?")
        + f"), selected AS (SELECT * FROM normalized WHERE {_IN_WINDOW}) "
        + _GROUP_SELECT
    )
    days = (start.date().isoformat(), end.date().isoformat())
    return sql, (*days, start.isoformat(), end.isoformat())


def _typed_readiness_sql(
    store: SqlObservationStore, start: datetime, end: datetime
) -> tuple[str, tuple[str, ...]]:
    """One set-based read of the window: typed-index seek when migrated, else JSON scan.

    Typed columns are written by the same MERGE as the JSON (``typed_values``), so
    the seek reads identical values. Rows whose typed columns are still NULL are
    read from canonical JSON (seek on ``quote_ts IS NULL``) so none is dropped and
    an invalid timestamp still fails explicitly.
    """
    days = (start.date().isoformat(), end.date().isoformat())
    bounds = (start.isoformat(), end.isoformat())
    index = store.READINESS_INDEX
    sql = (
        "WITH typed AS (SELECT w.observation_id, w.bookmaker, w.segment, w.market, "
        "SWITCHOFFSET(w.quote_ts, '+00:00') AS provider_time "
        f"FROM odds_observations w WITH (INDEX({index})) "
        "WHERE w.quote_ts >= CONVERT(datetimeoffset(7), ?, 127) "
        "AND w.quote_ts <= CONVERT(datetimeoffset(7), ?, 127)), "
        "untyped AS ("
        + _json_normalized(
            "quote_ts IS NULL AND provider_timestamp_date >= ? AND provider_timestamp_date <= ?"
        )
        + "), selected AS ("
        "SELECT o.game_id, JSON_VALUE(o.observation_json, '$.provider') AS provider, "
        "t.bookmaker, t.segment, t.market, t.provider_time FROM typed t "
        "JOIN odds_observations o ON o.observation_id = t.observation_id "
        f"UNION ALL SELECT * FROM untyped WHERE {_IN_WINDOW}) "
        + _GROUP_SELECT
    )
    return sql, (*bounds, *days, *bounds)


# --- Covered window read + immutable id -> (game, provider) cache (2026-11-25) ---------
#
# The typed readiness query joined every window row (~40-60k) back to the clustered
# table for ``game_id`` and the JSON ``provider``. The clustered key is a hash
# (``observation_id``), so each row is a random page read on a 23 GB serverless
# database with ~3 GB of memory: 100-360 s per snapshot (p50 174 s, 934 runs / 49.6 h
# in 14 days) with physical data reads at the cap every hour.
#
# The window itself is covered by the quote_ts index (key ``quote_ts``, included
# bookmaker/segment/market, and the clustered key ``observation_id``). Rows are
# insert-only (``MERGE ... WHEN NOT MATCHED``), so ``observation_id -> (game_id,
# provider)`` never changes once read: only ids not seen before are looked up (a few
# thousand per half hour). The mapping is kept in memory and in one small blob so a
# new Flex instance does not start cold. Counts stay exact: every window row is read,
# and any inconsistency falls back to the canonical query.

ID_CACHE_BLOB = "cache/readiness_obs_ids/v1.json.gz"
_ID_LOOKUP_CHUNK = 4000
_id_cache: dict[str, tuple[str, str]] = {}
_id_cache_state = {"loaded": False}
_id_cache_lock = threading.Lock()


def _id_cache_container() -> Any:
    try:
        from gbsv_nfl.storage.blob_sync import open_container

        return open_container()
    except Exception:  # pragma: no cover - cache is an optimisation only
        logger.warning("readiness id cache container unavailable", exc_info=True)
        return None


def _load_id_cache(container: Any) -> None:
    if _id_cache_state["loaded"]:
        return
    _id_cache_state["loaded"] = True
    if container is None:
        return
    try:
        payload = container.download_blob(ID_CACHE_BLOB)
        if not payload:
            return
        data = json.loads(gzip.decompress(payload))
        games, providers = data["games"], data["providers"]
        for oid, gi, pi in data["rows"]:
            _id_cache.setdefault(str(oid), (str(games[gi]), str(providers[pi])))
    except Exception:
        logger.warning("readiness id cache unreadable; rebuilding", exc_info=True)


def _save_id_cache(container: Any, keep: set[str]) -> None:
    for oid in [oid for oid in _id_cache if oid not in keep]:
        del _id_cache[oid]
    if container is None:
        return
    games: dict[str, int] = {}
    providers: dict[str, int] = {}
    rows = [
        [oid, games.setdefault(g, len(games)), providers.setdefault(p, len(providers))]
        for oid, (g, p) in sorted(_id_cache.items())
    ]
    body = {"version": 1, "games": list(games), "providers": list(providers), "rows": rows}
    try:
        container.upload_blob(ID_CACHE_BLOB, gzip.compress(json.dumps(body).encode()))
    except Exception:
        logger.warning("readiness id cache not persisted", exc_info=True)


def _window_ids_sql(index: str) -> str:
    return (
        "SELECT w.observation_id, w.bookmaker, w.segment, w.market, "
        "CONVERT(varchar(40), SWITCHOFFSET(w.quote_ts, '+00:00'), 127) "
        f"FROM odds_observations w WITH (INDEX({index})) "
        "WHERE w.quote_ts >= CONVERT(datetimeoffset(7), ?, 127) "
        "AND w.quote_ts <= CONVERT(datetimeoffset(7), ?, 127)"
    )


_ID_LOOKUP_SQL = (
    "SELECT o.observation_id, o.game_id, JSON_VALUE(o.observation_json, '$.provider') "
    "FROM OPENJSON(?) WITH (id NVARCHAR(255) '$') AS j "
    "JOIN odds_observations o ON o.observation_id = j.id"
)

_UNTYPED_WINDOW_SQL = (
    "SELECT game_id, provider, bookmaker, segment, market, "
    "CONVERT(varchar(40), provider_time, 127) FROM ("
    + _json_normalized(
        "quote_ts IS NULL AND provider_timestamp_date >= ? AND provider_timestamp_date <= ?"
    )
    + f") u WHERE {_IN_WINDOW}"
)


class _CacheMiss(RuntimeError):
    """A window id had no (game, provider) after lookup; use the canonical query."""


def _cached_rows(
    store: SqlObservationStore, cursor: Any, start: datetime, end: datetime
) -> tuple[list[tuple[Any, ...]], int, int]:
    """Row-level (game, provider, book, segment, market, ts) for the whole window."""
    bounds = (start.isoformat(), end.isoformat())
    days = (start.date().isoformat(), end.date().isoformat())
    cursor.execute(_window_ids_sql(store.READINESS_INDEX), bounds)
    window = [tuple(row) for row in cursor]
    container = _id_cache_container()
    with _id_cache_lock:
        _load_id_cache(container)
        missing = sorted({str(row[0]) for row in window if str(row[0]) not in _id_cache})
        for i in range(0, len(missing), _ID_LOOKUP_CHUNK):
            cursor.execute(_ID_LOOKUP_SQL, (json.dumps(missing[i : i + _ID_LOOKUP_CHUNK]),))
            for oid, game, provider in cursor:
                if game is not None and provider is not None:
                    _id_cache[str(oid)] = (str(game), str(provider))
        rows: list[tuple[Any, ...]] = []
        for oid, book, segment, market, ts in window:
            identity = _id_cache.get(str(oid))
            if identity is None:
                raise _CacheMiss(str(oid))
            rows.append((identity[0], identity[1], book, segment, market, ts))
        if missing:
            _save_id_cache(container, {str(row[0]) for row in window})
    cursor.execute(_UNTYPED_WINDOW_SQL, (*days, *bounds))
    untyped = [tuple(row) for row in cursor]
    return rows + untyped, len(window), len(missing)


def _aggregate_rows(rows: Iterable[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Same shape as ``_GROUP_SELECT``: (game, provider, book, date, seg, market, n, max)."""
    groups: dict[tuple[Any, ...], list[Any]] = {}
    for game, source, book, segment, market, ts in rows:
        if any(v is None for v in (game, source, book, segment, market, ts)):
            raise ValueError("SQL observation summary contains missing required fields")
        when = parse_utc(str(ts))  # SQL datetime2 values arrive offset-less but are UTC
        key = (game, source, book, when.date().isoformat(), segment, market)
        entry = groups.get(key)
        if entry is None:
            groups[key] = [1, when, str(ts)]
        else:
            entry[0] += 1
            if when > entry[1]:
                entry[1], entry[2] = when, str(ts)
    return [(*key, n, raw) for key, (n, _when, raw) in groups.items()]


def _sql_groups(
    store: SqlObservationStore, start: datetime, end: datetime
) -> Generator[_Group, None, None]:
    """Aggregate exact counts; include invalid timestamps so they fail explicitly.

    A date-index predicate bounds the source scan. The inclusive provider timestamp
    predicate is applied before grouping, with offset conversion before UTC dates.
    Once the versioned quote_ts index exists the window is a typed-index seek
    (rows with NULL typed columns still come from canonical JSON).
    No UPDATE, migration, rank reduction, TOP, or representative-quote shortcut is used.
    """
    cursor: Any = store._get_connection().cursor()
    try:
        typed = False
        cached = False
        try:
            ready = store.readiness_index_ready(cursor)
            typed = bool(ready)
            # Real stores return bools; only then is the covered/cached path used.
            cached = ready is True and store._game_id_column_exists(cursor) is True
        except Exception:
            logger.warning("readiness index state unavailable; using JSON read", exc_info=True)
        source: Iterable[Any] = cursor
        if cached:
            try:
                rows, window_rows, lookups = _cached_rows(store, cursor, start, end)
                source = _aggregate_rows(rows)
                logger.info(
                    "READINESS_QUERY: path=typed_index_cached window_rows=%d id_lookups=%d",
                    window_rows,
                    lookups,
                )
            except Exception:
                # Never fail readiness on the cached path; the joined query is canonical.
                logger.exception("Cached readiness read failed; using typed join")
                cached = False
                source = cursor
        if typed and not cached:
            try:
                cursor.execute(*_typed_readiness_sql(store, start, end))
            except Exception:
                # Never fail readiness on the indexed path; the JSON read is canonical.
                logger.exception("Typed readiness query failed; using JSON read")
                typed = False
        if not typed:
            cursor.execute(*_json_readiness_sql(start, end))
        if not cached:
            logger.info("READINESS_QUERY: path=%s", "typed_index" if typed else "json_scan")
        for row in source:
            if any(row[i] is None for i in range(8)):
                raise ValueError("SQL observation summary contains missing required fields")
            timestamp_value = datetime.fromisoformat(str(row[7]).replace("Z", "+00:00"))
            if timestamp_value.utcoffset() is None or not start <= timestamp_value <= end:
                raise ValueError("SQL observation summary is outside the requested UTC window")
            yield (
                str(row[0]), str(row[1]), str(row[2]), date.fromisoformat(str(row[3])),
                Segment(row[4]), Market(row[5]), int(row[6]), timestamp_value,
            )
    finally:
        cursor.close()


def collect_readiness_observations(
    store: ObservationStoreProtocol,
    start_utc: datetime,
    end_utc: datetime,
    *,
    provider: str,
    date_str: str,
) -> tuple[FreshnessReport, tuple[EventBookCoverageReport, ...]]:
    """Return the same counts/freshness as the full-window reference implementation."""
    if start_utc.utcoffset() is None or end_utc.utcoffset() is None:
        raise ValueError("Readiness requires timezone-aware bounds")
    start, end = start_utc.astimezone(UTC), end_utc.astimezone(UTC)
    if start > end:
        raise ValueError("Readiness start must not be after end")
    started = time.monotonic()
    if isinstance(store, SqlObservationStore):
        with closing(_sql_groups(store, start, end)) as groups:
            result = _summary(groups, provider=provider, date_str=date_str)
        logger.info(
            "READINESS_OBSERVATIONS: backend=sql observations=%d groups=%d elapsed_s=%.3f",
            result[0].observation_count, len(result[1]), time.monotonic() - started,
        )
        return result
    rows = (
        (
            obs.game_id, obs.provider, obs.bookmaker, obs.provider_timestamp_utc.date(),
            obs.segment, obs.market, 1, obs.provider_timestamp_utc,
        )
        for obs in store.iter_between_utc(start, end)
    )
    return _summary(rows, provider=provider, date_str=date_str)
