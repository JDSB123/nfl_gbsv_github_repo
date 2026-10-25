"""Exact readiness counts without materializing an entire SQL quote window.

SQL reduces normalized observations to event/book/date/cell counts at the source.
The portable path consumes observations once. Neither path truncates games, drops
live quotes, changes freshness bounds, or substitutes a cached readiness verdict.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Generator, Iterable
from contextlib import closing
from datetime import UTC, date, datetime
from typing import Any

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


def _sql_groups(
    store: SqlObservationStore, start: datetime, end: datetime
) -> Generator[_Group, None, None]:
    """Aggregate exact counts; include invalid timestamps so they fail explicitly.

    A date-index predicate bounds the source scan. The inclusive provider timestamp
    predicate is applied before grouping, with offset conversion before UTC dates.
    Canonical JSON fields are used even if typed columns are missing or incorrect.
    No UPDATE, migration, rank reduction, TOP, or representative-quote shortcut is used.
    """
    cursor: Any = store._get_connection().cursor()
    try:
        timestamp = "TRY_CONVERT(datetimeoffset(7), JSON_VALUE(observation_json, "
        timestamp += "'$.provider_timestamp_utc'), 127)"
        expressions = []
        for field in ("game_id", "provider", "bookmaker", "segment", "market"):
            expression = f"JSON_VALUE(observation_json, '$.{field}')"
            expressions.append(f"{expression} AS {field}")
        sql = (
            "WITH normalized AS (SELECT "
            + ", ".join(expressions)
            + f", SWITCHOFFSET({timestamp}, '+00:00') AS provider_time "
            "FROM odds_observations WHERE provider_timestamp_date >= ? "
            "AND provider_timestamp_date <= ?), "
            "selected AS (SELECT * FROM normalized WHERE "
            "(provider_time >= CONVERT(datetimeoffset(7), ?, 127) "
            "AND provider_time <= CONVERT(datetimeoffset(7), ?, 127)) "
            "OR provider_time IS NULL) "
            "SELECT game_id, provider, bookmaker, "
            "CONVERT(char(10), provider_time, 23), segment, market, COUNT_BIG(*), "
            "CONVERT(varchar(40), MAX(provider_time), 127) "
            "FROM selected GROUP BY game_id, provider, bookmaker, "
            "CONVERT(char(10), provider_time, 23), segment, market"
        )
        cursor.execute(
            sql,
            (start.date().isoformat(), end.date().isoformat(), start.isoformat(), end.isoformat()),
        )
        for row in cursor:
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
