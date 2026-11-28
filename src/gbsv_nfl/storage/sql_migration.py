"""Memory-bounded SQLite -> Azure SQL migration and parity helpers.

The SQLite observation store is hundreds of MB; never load it fully. The blob is
streamed to local disk once (cached by ETag-less age), then read in keyset chunks.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.models import DroppedQuote, OddsObservation
from gbsv_nfl.storage.sql_observations import SqlObservationStore

STORE_BLOB_NAME = "silver/odds_observations.sqlite3"
CACHE_DIR = Path("/tmp/gbsv_sql_migrate")
CACHE_PATH = CACHE_DIR / "odds_observations.sqlite3"
CACHE_MAX_AGE_SECONDS = 6 * 3600


def ensure_local_snapshot(*, refresh: bool = False) -> tuple[Path, bool]:
    """Stream the SQLite blob to /tmp unless a recent cached copy exists."""
    from gbsv_nfl.storage.blob_sync import open_container

    if (
        not refresh
        and CACHE_PATH.exists()
        and time.time() - CACHE_PATH.stat().st_mtime < CACHE_MAX_AGE_SECONDS
    ):
        return CACHE_PATH, False
    container = open_container()
    if container is None:
        raise RuntimeError("Blob persistence not configured")
    tmp_path = CACHE_DIR / "odds_observations.sqlite3.part"
    result = container.download_blob_with_etag_streaming(STORE_BLOB_NAME, tmp_path)
    if result is None:
        raise RuntimeError(f"SQLite store blob not found: {STORE_BLOB_NAME}")
    tmp_path.replace(CACHE_PATH)
    return CACHE_PATH, True


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _bulk_insert_missing(
    cursor: Any, table: str, key: str, columns: tuple[str, ...], rows: list[tuple[Any, ...]]
) -> int:
    """Insert rows whose key is absent, via a temp staging table (idempotent)."""
    if not rows:
        return 0
    cols = ", ".join(columns)
    cursor.execute(f"SELECT TOP 0 {cols} INTO #stage FROM {table}")
    # Multi-row VALUES batches (SQL Server caps a statement at 2100 parameters).
    # fast_executemany is avoided: it truncates NVARCHAR(MAX) JSON payloads.
    per_row = len(columns)
    batch_rows = max(1, min(1000, 2000 // per_row))
    row_sql = "(" + ", ".join("?" for _ in columns) + ")"
    for start in range(0, len(rows), batch_rows):
        batch = rows[start : start + batch_rows]
        values = ", ".join(row_sql for _ in batch)
        params = [value for row in batch for value in row]
        cursor.execute(f"INSERT INTO #stage ({cols}) VALUES {values}", params)
    cursor.execute(
        f"INSERT INTO {table} ({cols}) SELECT {cols} FROM #stage s "
        f"WHERE NOT EXISTS (SELECT 1 FROM {table} t WHERE t.{key} = s.{key})"
    )
    inserted = int(cursor.rowcount)
    cursor.execute("DROP TABLE #stage")
    return inserted


def migrate_chunk(
    sql_store: SqlObservationStore,
    *,
    after: str,
    limit: int,
    include_dropped: bool,
    dry_run: bool,
    refresh: bool,
) -> dict[str, Any]:
    path, downloaded = ensure_local_snapshot(refresh=refresh)
    src = _ro(path)
    try:
        total = src.execute("SELECT COUNT(*) FROM odds_observations").fetchone()[0]
        dropped_total = src.execute("SELECT COUNT(*) FROM dropped_quotes").fetchone()[0]
        rows = src.execute(
            "SELECT observation_id, provider_timestamp_date, observation_json "
            "FROM odds_observations WHERE observation_id > ? "
            "ORDER BY observation_id LIMIT ?",
            (after, limit),
        ).fetchall()
        dropped_rows = (
            src.execute(
                "SELECT dropped_json FROM dropped_quotes ORDER BY dropped_quote_id"
            ).fetchall()
            if include_dropped
            else []
        )
    finally:
        src.close()
    response: dict[str, Any] = {
        "action": "migrate",
        "dry_run": dry_run,
        "snapshot_downloaded": downloaded,
        "sqlite_observations": total,
        "sqlite_dropped": dropped_total,
        "after": after,
        "chunk_size": len(rows),
        "next_after": rows[-1][0] if len(rows) == limit else None,
    }
    if dry_run:
        return response
    sql_store.initialize_schema()
    conn = sql_store._get_connection()
    cursor = conn.cursor()
    obs_rows: list[tuple[Any, ...]] = []
    for observation_id, _date, raw in rows:
        model = OddsObservation.model_validate_json(raw)
        obs_rows.append(
            (
                observation_id,
                model.provider_timestamp_utc.date().isoformat(),
                model.model_dump_json(),
            )
        )
    response["inserted"] = _bulk_insert_missing(
        cursor,
        "odds_observations",
        "observation_id",
        ("observation_id", "provider_timestamp_date", "observation_json"),
        obs_rows,
    )
    response["duplicates"] = len(obs_rows) - response["inserted"]
    if include_dropped:
        quotes = [DroppedQuote.model_validate_json(r[0]) for r in dropped_rows]
        inserted, duplicates = sql_store.persist_dropped(quotes)
        response["dropped_inserted"] = inserted
        response["dropped_duplicates"] = duplicates
    conn.commit()
    return response


def _checksum(raw: str, model: type[OddsObservation]) -> str:
    canonical = model.model_validate_json(raw).model_dump_json()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def check_parity_streaming(
    sql_store: SqlObservationStore, *, sample_size: int, refresh: bool = True
) -> dict[str, Any]:
    path, downloaded = ensure_local_snapshot(refresh=refresh)
    src = _ro(path)
    conn = sql_store._get_connection()
    cursor = conn.cursor()
    try:
        lite_by_date = dict(
            src.execute(
                "SELECT provider_timestamp_date, COUNT(*) FROM odds_observations "
                "GROUP BY provider_timestamp_date"
            ).fetchall()
        )
        cursor.execute(
            "SELECT CONVERT(varchar(10), provider_timestamp_date, 23), COUNT_BIG(*) "
            "FROM odds_observations GROUP BY provider_timestamp_date"
        )
        sql_by_date = {str(d): int(n) for d, n in cursor.fetchall()}
        missing_dates = {
            d: {"sqlite": n, "sql": sql_by_date.get(d, 0)}
            for d, n in lite_by_date.items()
            if sql_by_date.get(d, 0) < n
        }
        extra_dates = {
            d: {"sqlite": lite_by_date.get(d, 0), "sql": n}
            for d, n in sql_by_date.items()
            if n > lite_by_date.get(d, 0)
        }
        by_season: dict[str, dict[str, int]] = {}
        for d, n in lite_by_date.items():
            by_season.setdefault(d[:4], {"sqlite": 0, "sql": 0})["sqlite"] += n
        for d, n in sql_by_date.items():
            by_season.setdefault(d[:4], {"sqlite": 0, "sql": 0})["sql"] += n
        lite_dropped = src.execute("SELECT COUNT(*) FROM dropped_quotes").fetchone()[0]
        cursor.execute("SELECT COUNT_BIG(*) FROM dropped_quotes")
        sql_dropped = int(cursor.fetchone()[0])
        samples = src.execute(
            "SELECT observation_id, observation_json FROM odds_observations "
            "ORDER BY RANDOM() LIMIT ?",
            (sample_size,),
        ).fetchall()
        mismatches: list[str] = []
        for observation_id, raw in samples:
            cursor.execute(
                "SELECT observation_json FROM odds_observations WHERE observation_id = ?",
                (observation_id,),
            )
            row = cursor.fetchone()
            if row is None:
                mismatches.append(f"missing:{observation_id}")
            elif _checksum(raw, OddsObservation) != _checksum(row[0], OddsObservation):
                mismatches.append(f"checksum:{observation_id}")
    finally:
        src.close()
    lite_total = sum(lite_by_date.values())
    sql_total = sum(sql_by_date.values())
    passed = not missing_dates and not mismatches and sql_dropped >= lite_dropped
    return {
        "action": "parity",
        "snapshot_downloaded": downloaded,
        "sqlite_observations": lite_total,
        "sql_observations": sql_total,
        "sqlite_dropped": lite_dropped,
        "sql_dropped": sql_dropped,
        "latest_date": {
            "sqlite": max(lite_by_date, default=None),
            "sql": max(sql_by_date, default=None),
        },
        "by_season": by_season,
        "dates_missing_in_sql": dict(list(missing_dates.items())[:20]),
        "dates_missing_in_sql_count": len(missing_dates),
        "dates_with_sql_extras": dict(list(extra_dates.items())[:20]),
        "samples_checked": len(samples),
        "sample_mismatches": mismatches[:20],
        "all_checks_passed": passed,
        "note": json.dumps(
            "SQL may exceed SQLite by rows dual-written after the snapshot; pass requires "
            "no SQLite row missing from SQL"
        ),
    }
