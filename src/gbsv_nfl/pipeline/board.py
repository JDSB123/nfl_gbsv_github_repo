"""Production 15-cell board. Capture is optional. Decision stays PASS."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gbsv_nfl.dashboard.render import write_cells_csv, write_cells_html
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.evaluation.cells import build_game_cells
from gbsv_nfl.evaluation.coverage_matrix import build_coverage_matrix, matrix_dict
from gbsv_nfl.evaluation.grading import CellGrade, grade_board
from gbsv_nfl.evaluation.policy import MODEL_VERSION
from gbsv_nfl.evaluation.predictions import PredictionCell, build_prediction_cells
from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshot
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore


def _payload_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _select_games(
    records: tuple[NflverseScheduleRecord, ...],
    now: datetime,
) -> tuple[NflverseScheduleRecord, ...]:
    upcoming = tuple(
        record
        for record in records
        if record.game.status is GameStatus.SCHEDULED and record.game.scheduled_start_utc >= now
    )
    return upcoming[:32] or records[:16]


@dataclass(frozen=True, slots=True)
class BoardRunResult:
    run_id: str
    model_version: str
    season: int
    game_count: int
    cell_count: int
    quoted_cell_games: int
    full_15_union_count: int
    full_15_book_game_count: int
    capture: dict[str, Any] | None
    output_dir: str
    board_sha256: str


def run_prediction_board(
    settings: Settings,
    season: int,
    *,
    capture_limit: int = 0,
    now_utc: datetime | None = None,
) -> BoardRunResult:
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
        try:
            result = capture_next_odds_snapshot(
                adapter, schedule.records, observation_store, now_utc=now
            )
            capture = {
                "game_id": result.game_id,
                "provider_event_id": result.provider_event_id,
                "observed_count": result.observed_count,
                "inserted_count": result.write_result.inserted_count,
                "duplicate_count": result.write_result.duplicate_count,
            }
        except ValueError as error:
            capture = {"skipped": True, "reason": str(error)}

    observations = observation_store.all()
    selected = _select_games(schedule.records, now)
    games: list[CanonicalGame] = []
    prediction_rows: list[tuple[CanonicalGame, tuple[PredictionCell, ...]]] = []
    state_rows = []
    for record in selected:
        cells = build_prediction_cells(record.game, observations, as_of_utc=now)
        if len(cells) != EXPECTED_CELLS_PER_GAME:
            raise RuntimeError("board lost the 15-cell invariant")
        prediction_rows.append((record.game, cells))
        state_rows.append((record.game, build_game_cells(record.game, observations, as_of_utc=now)))
        games.append(record.game)

    matrix = build_coverage_matrix(observations, games)
    out_dir = (
        settings.gbsv_nfl_data_dir / "predictions" / f"model={MODEL_VERSION}" / f"run={run_id}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    games_payload = []
    for game, cells in prediction_rows:
        games_payload.append(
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
        )
    payload = {
        "run_id": run_id,
        "model_version": MODEL_VERSION,
        "season": season,
        "generated_at_utc": now.isoformat(),
        "staking_policy": "PASS",
        "game_count": len(prediction_rows),
        "games": games_payload,
        "capture": capture,
        "coverage_matrix": matrix_dict(matrix),
    }
    digest = _payload_hash(payload)
    payload["board_sha256"] = digest
    (out_dir / "board.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_cells_csv(out_dir / "live_cells.csv", state_rows)
    write_cells_html(
        out_dir / "dashboard.html",
        state_rows,
        title=f"GBSV NFL prediction board {season} {MODEL_VERSION}",
        generated_at_utc=now.isoformat(),
    )
    latest = settings.gbsv_nfl_data_dir / "predictions" / "latest.json"
    latest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    full_15_union = sum(
        sum(cell.availability.value == "AVAILABLE" for cell in cells) == 15
        for _, cells in prediction_rows
    )
    quoted_games = sum(
        any(cell.availability.value == "AVAILABLE" for cell in cells)
        for _, cells in prediction_rows
    )
    return BoardRunResult(
        run_id=run_id,
        model_version=MODEL_VERSION,
        season=season,
        game_count=len(prediction_rows),
        cell_count=len(prediction_rows) * EXPECTED_CELLS_PER_GAME,
        quoted_cell_games=quoted_games,
        full_15_union_count=full_15_union,
        full_15_book_game_count=matrix.full_15_book_game_count,
        capture=capture,
        output_dir=str(out_dir),
        board_sha256=digest,
    )


def grade_prediction_board(
    cells: tuple[PredictionCell, ...],
    *,
    fg_home: int | None,
    fg_away: int | None,
    h1_home: int | None = None,
    h1_away: int | None = None,
    q1_home: int | None = None,
    q1_away: int | None = None,
    void: bool = False,
    output_path: Path | None = None,
) -> tuple[CellGrade, ...]:
    grades = grade_board(
        cells,
        fg_home=fg_home,
        fg_away=fg_away,
        h1_home=h1_home,
        h1_away=h1_away,
        q1_home=q1_home,
        q1_away=q1_away,
        void=void,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps([grade.model_dump(mode="json") for grade in grades], indent=2),
            encoding="utf-8",
        )
    return grades


def load_latest_board(data_dir: Path) -> dict[str, Any] | None:
    latest = data_dir / "predictions" / "latest.json"
    if not latest.is_file():
        return None
    loaded = json.loads(latest.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return None
    return loaded
