"""Read-only export of Azure SQL odds observations to a gzip CSV blob.

Research helper: dumps one season's spread/total quotes (all books, all timestamps)
so offline analysis can run without direct SQL network access. SELECT-only; it never
writes to SQL. Lives under ``storage/`` so it never changes the model fingerprint.
"""

from __future__ import annotations

import csv
import gzip
import io
from collections.abc import Iterable, Iterator, Sequence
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
FETCH_BATCH = 5000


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


def export_season(
    connection: Any, fh: IO[bytes], *, season: int, markets: Sequence[str] = DEFAULT_MARKETS
) -> int:
    """Run the read-only query on ``connection`` and stream it to ``fh``."""
    start, end = season_window(season)
    cursor = connection.cursor()
    try:
        cursor.execute(build_export_query(markets), (start, end, *markets))
        return write_csv_gz(iter_rows(cursor), fh)
    finally:
        cursor.close()


def export_blob_name(season: int, date_tag: str) -> str:
    return f"exports/odds_observations/{season}_spread_total_{date_tag}.csv.gz"
