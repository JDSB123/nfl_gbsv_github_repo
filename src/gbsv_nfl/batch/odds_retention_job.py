"""``python -m gbsv_nfl.batch_job odds-retention [--apply] [--max-games N] [--max-minutes M]``.

Operator-started only (no timer): see docs/runbooks/ODDS_RETENTION.md. Dry run unless
``--apply``. Runs on the train Container Apps Job (3 h timeout) with an args override.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gbsv_nfl.storage.odds_retention import (
    RetentionReport,
    ScheduledGame,
    new_run_id,
    run_retention,
)

logger = logging.getLogger(__name__)

# The train job's replica timeout is 180 min. The budget is checked only between games, so
# it must leave room for the inventory (~8 min) plus one slow final game (~45 min seen).
MAX_MINUTES_DEFAULT = 120.0
MAX_MINUTES_CAP = 120.0
# Per-statement limit on the retention connection. A normal delete chunk takes seconds and a
# game's read a few minutes; a statement stalled past this fails that game (failed/partial,
# exact counts) instead of hanging until the replica timeout kills the run unreported.
STATEMENT_TIMEOUT_S = 600


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="odds-retention")
    parser.add_argument("--apply", action="store_true", help="archive and delete (default: plan)")
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=MAX_MINUTES_DEFAULT)
    args = parser.parse_args(argv)
    if args.max_games is not None and args.max_games < 1:
        parser.error("--max-games must be >= 1")
    if not 1.0 <= args.max_minutes <= MAX_MINUTES_CAP:
        parser.error(
            f"--max-minutes must be within 1..{MAX_MINUTES_CAP:g} (the job timeout is 180 min)"
        )
    return args


def _load_schedule(seasons: set[int]) -> tuple[Mapping[str, ScheduledGame], set[int]]:
    """Canonical game id -> (season, kickoff) from the nflverse schedules."""
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.settings import Settings
    from gbsv_nfl.storage.raw import RawObjectStore

    data_dir = Path(Settings().gbsv_nfl_data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    schedules = NflverseSchedules(RawObjectStore(data_dir))
    games: dict[str, ScheduledGame] = {}
    loaded: set[int] = set()
    for season in sorted(seasons):
        try:
            ingestion = schedules.fetch(season)
        except Exception:
            # Unloaded season: its games are kept (reason not_in_schedule).
            logger.warning("odds retention: schedule %s unavailable", season, exc_info=True)
            continue
        loaded.add(season)
        for record in ingestion.records:
            games[record.game.game_id] = ScheduledGame(
                season=season, kickoff_utc=record.game.scheduled_start_utc
            )
    return games, loaded


def run_odds_retention_once(argv: list[str]) -> RetentionReport:
    from gbsv_nfl.settings import Settings
    from gbsv_nfl.storage.blob_sync import open_container
    from gbsv_nfl.storage.sql_observations import SqlObservationStore

    args = parse_args(argv)
    settings = Settings()
    if not settings.sql_server_name or not settings.sql_database_name:
        raise RuntimeError("SQL observation store is not configured")
    client_id = (
        os.environ.get("AZURE_CLIENT_ID", "").strip()
        or os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112
    )
    store = SqlObservationStore(
        server=settings.sql_server_name,
        database=settings.sql_database_name,
        client_id=client_id or None,
    )
    container: Any = open_container()
    now = datetime.now(UTC)
    run_id = new_run_id(now)
    try:
        conn = store._get_connection()
        conn.timeout = STATEMENT_TIMEOUT_S  # pyodbc query timeout for every later statement
        report = run_retention(
            conn,
            container,
            _load_schedule,
            now_utc=now,
            run_id=run_id,
            apply=args.apply,
            max_games=args.max_games,
            max_minutes=args.max_minutes,
        )
    finally:
        store.close()
    logger.info(report.summary())
    eligible = [d for d in report.decisions if d.eligible]
    logger.info(
        "ODDS_RETENTION_PLAN %s",
        json.dumps(
            {
                "run_id": report.run_id,
                "mode": report.mode,
                "eligible_games": [d.game_id for d in eligible],
                "kept_by_reason": report.kept_by_reason,
            }
        ),
    )
    return report
