"""Read-only export of Azure SQL odds observations to a gzip CSV blob.

Research helper: dumps one season's spread/total quotes (all books, all timestamps)
so offline analysis can run without direct SQL network access. SELECT-only; it never
writes to SQL. Lives under ``storage/`` so it never changes the model fingerprint.
"""

from __future__ import annotations

import contextlib
import csv
import gzip
import io
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import IO, Any

EXPORT_COLUMNS: tuple[str, ...] = (
    "observation_id",
    "game_id",
    "provider_event_id",
    "bookmaker",
    "segment",
    "market",
    "side",
    "line",
    "american_price",
    "provider_timestamp_utc",
    "is_live",
)
DEFAULT_MARKETS: tuple[str, ...] = ("spread", "total")
# Increased batch size to reduce SQL round-trips (was 5000)
FETCH_BATCH = 10000
# Retry configuration for transient SQL failures
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0  # seconds, exponential backoff


def build_export_query(markets: Sequence[str]) -> str:
    """Parameterized SELECT for one season window; markets are bound as parameters."""
    if not markets:
        raise ValueError("at least one market is required")
    placeholders = ", ".join("?" for _ in markets)
    return (
        "SELECT observation_id, "
        "JSON_VALUE(observation_json, '$.game_id'), "
        "JSON_VALUE(observation_json, '$.provider_event_id'), "
        "JSON_VALUE(observation_json, '$.bookmaker'), "
        "JSON_VALUE(observation_json, '$.segment'), "
        "JSON_VALUE(observation_json, '$.market'), "
        "JSON_VALUE(observation_json, '$.side'), "
        "JSON_VALUE(observation_json, '$.line'), "
        "JSON_VALUE(observation_json, '$.american_price'), "
        "JSON_VALUE(observation_json, '$.provider_timestamp_utc'), "
        "JSON_VALUE(observation_json, '$.is_live') "
        "FROM odds_observations "
        "WHERE provider_timestamp_date >= ? AND provider_timestamp_date < ? "
        f"AND JSON_VALUE(observation_json, '$.market') IN ({placeholders}) "
        "ORDER BY observation_id"
    )


def season_window(season: int) -> tuple[str, str]:
    """NFL season date window [Aug 1 season, Mar 1 season+1)."""
    return f"{season}-08-01", f"{season + 1}-03-01"


def iter_rows(cursor: Any, batch: int = FETCH_BATCH) -> Iterator[Sequence[Any]]:
    while True:
        rows = cursor.fetchmany(batch)
        if not rows:
            return
        yield from rows


def write_csv_gz(rows: Iterable[Sequence[Any]], fh: IO[bytes]) -> int:
    """Write header + rows as gzip CSV into ``fh``; returns the data row count."""
    count = 0
    with gzip.GzipFile(fileobj=fh, mode="wb") as gz:
        text = io.TextIOWrapper(gz, encoding="utf-8", newline="")
        writer = csv.writer(text)
        writer.writerow(EXPORT_COLUMNS)
        for row in rows:
            writer.writerow(["" if v is None else v for v in row])
            count += 1
        text.flush()
        text.detach()
    return count


def export_season_with_retry(
    connection_factory: Callable[[], Any],
    fh: IO[bytes],
    *,
    season: int,
    markets: Sequence[str] = DEFAULT_MARKETS,
) -> int:
    """Run the read-only query with retry on transient failures.
    
    Args:
        connection_factory: Callable that returns a fresh DB connection per attempt
        fh: File handle (must support seek/truncate for retry)
        season: NFL season year
        markets: Market types to export
    
    Returns:
        Count of data rows exported
        
    Notes:
        - Rewinds and truncates fh on each retry to prevent partial writes
        - Opens fresh connection per attempt to avoid stale/broken connections
        - Retries SQL transient errors (timeout, connection, network, deadlock)
    """
    for attempt in range(MAX_RETRIES):
        try:
            # Rewind and truncate file handle to clear any partial write from previous attempt
            if attempt > 0:
                fh.seek(0)
                fh.truncate()
            
            # Open a fresh connection for every attempt and always close it afterwards.
            connection = connection_factory()
            try:
                return _export_season_once(connection, fh, season=season, markets=markets)
            finally:
                with contextlib.suppress(Exception):
                    connection.close()
        except Exception as e:
            # Retry on SQL transient errors (not HTTP 504/gateway - those are outside SQL)
            error_msg = str(e).lower()
            is_transient = any(
                keyword in error_msg
                for keyword in ["timeout", "connection", "network", "deadlock"]
            )
            
            if not is_transient or attempt == MAX_RETRIES - 1:
                # Not transient or final attempt - re-raise
                raise
            
            # Exponential backoff
            wait = RETRY_BACKOFF_BASE ** (attempt + 1)
            time.sleep(wait)
            # Retry on next iteration
    
    # Should never reach here
    raise RuntimeError("Export failed after retries")


def _export_season_once(
    connection: Any, fh: IO[bytes], season: int, markets: Sequence[str]
) -> int:
    """Single attempt to export season (no retry logic)."""
    start, end = season_window(season)
    cursor = connection.cursor()
    try:
        cursor.execute(build_export_query(markets), (start, end, *markets))
        return write_csv_gz(iter_rows(cursor), fh)
    finally:
        cursor.close()


# Legacy name for backward compatibility
def export_season(
    connection: Any, fh: IO[bytes], *, season: int, markets: Sequence[str] = DEFAULT_MARKETS
) -> int:
    """Run the read-only query on ``connection`` and stream it to ``fh``.
    
    This is the legacy non-retry version. Use export_season_with_retry for
    production to handle transient SQL failures.
    """
    return _export_season_once(connection, fh, season, markets)


def export_blob_name(season: int, date_tag: str) -> str:
    return f"exports/odds_observations/{season}_spread_total_{date_tag}.csv.gz"
