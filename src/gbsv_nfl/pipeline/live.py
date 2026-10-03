"""Live dry-run: schedule, optional current quotes, explicit 15-cell outputs."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from gbsv_nfl.dashboard.render import write_cells_csv, write_cells_html
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, MarketState
from gbsv_nfl.evaluation.cells import build_game_cells
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date
from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshot
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore


@dataclass(frozen=True, slots=True)
class LiveDryRunResult:
    run_id: str
    season: int
    game_count: int
    quoted_cell_games: int
    full_15_count: int
    capture: dict[str, Any] | None
    output_dir: str


def run_live_dry_run(
    settings: Settings,
    season: int,
    *,
    capture_limit: int = 1,
    now_utc: datetime | None = None,
) -> LiveDryRunResult:
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    observation_store = ObservationStore(settings.gbsv_nfl_data_dir)
    schedule = NflverseSchedules(raw_store).fetch(season)
    capture: dict[str, Any] | None = None
    if (
        capture_limit > 0
        and settings.the_odds_api_key
        and settings.the_odds_api_key.get_secret_value()
    ):
        adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
        last_error: str | None = None
        try:
            result = capture_next_odds_snapshot(
                adapter,
                schedule.records,
                observation_store,
                region=settings.the_odds_api_regions,
                now_utc=now,
            )
            capture = {
                "game_id": result.game_id,
                "provider_event_id": result.provider_event_id,
                "observed_count": result.observed_count,
                "inserted_count": result.write_result.inserted_count,
                "duplicate_count": result.write_result.duplicate_count,
            }
        except ValueError as error:
            last_error = str(error)
            capture = {"skipped": True, "reason": last_error}

    observations = observation_store.all()
    upcoming = tuple(
        record
        for record in schedule.records
        if record.game.status is GameStatus.SCHEDULED and record.game.scheduled_start_utc >= now
    )
    selected: tuple[NflverseScheduleRecord, ...] = upcoming[:32]
    rows: list[tuple[CanonicalGame, tuple[MarketState, ...]]] = []
    for record in selected:
        cells = build_game_cells(record.game, observations, as_of_utc=now)
        rows.append((record.game, cells))

    out_dir = settings.gbsv_nfl_data_dir / "pipeline" / now.date().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "season": season,
        "generated_at_utc": now.isoformat(),
        "game_count": len(rows),
        "games": [
            {
                "game": {
                    "game_id": game.game_id,
                    "season": game.season,
                    "week": game.week,
                    "kickoff_utc": game.scheduled_start_utc.isoformat(),
                    "home_team_id": game.home_team_id,
                    "away_team_id": game.away_team_id,
                    "status": game.status.value,
                },
                "cells": [cell.model_dump(mode="json") for cell in cells],
                "quoted_cell_count": sum(
                    cell.availability.value == "AVAILABLE" for cell in cells
                ),
            }
            for game, cells in rows
        ],
        "capture": capture,
        "coverage_groups": len(coverage_by_event_book_date(observations)),
    }
    (out_dir / "live_cells.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_cells_csv(out_dir / "live_cells.csv", rows)
    write_cells_html(
        out_dir / "dashboard.html",
        rows,
        title=f"GBSV NFL live dry-run {season}",
        generated_at_utc=now.isoformat(),
    )
    full_15 = sum(
        sum(cell.availability.value == "AVAILABLE" for cell in cells) == 15 for _, cells in rows
    )
    quoted_games = sum(
        any(cell.availability.value == "AVAILABLE" for cell in cells) for _, cells in rows
    )
    (out_dir / "live_summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "season": season,
                "game_count": len(rows),
                "quoted_cell_games": quoted_games,
                "full_15_count": full_15,
                "output_dir": str(out_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return LiveDryRunResult(
        run_id=run_id,
        season=season,
        game_count=len(rows),
        quoted_cell_games=quoted_games,
        full_15_count=full_15,
        capture=capture,
        output_dir=str(out_dir),
    )


def result_dict(result: LiveDryRunResult) -> dict[str, Any]:
    return asdict(result)
