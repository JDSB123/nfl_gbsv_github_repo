"""Production 15-cell board. Capture is optional. Decision stays PASS by default."""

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
from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshots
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
    return upcoming[:32]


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
    unlock_staking: bool = False,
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
            result = capture_next_odds_snapshots(
                adapter,
                schedule.records,
                observation_store,
                region=settings.the_odds_api_regions,
                max_events=capture_limit,
                now_utc=now,
            )
            capture = result.as_dict()
        except ValueError as error:
            capture = {
                "skipped": True,
                "reason": str(error),
                "requested_event_limit": capture_limit,
                "captured_event_count": 0,
                "game_ids": [],
            }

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
        "staking_override_requested": unlock_staking,
        "staking_override_status": (
            "REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE"
            if unlock_staking
            else "NOT_REQUESTED"
        ),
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
    
    from gbsv_nfl.tracking.publisher import publish_board_to_ledger
    try:
        inserted, duplicate = publish_board_to_ledger(
            payload, settings.gbsv_nfl_data_dir, now_utc=now
        )
        import logging
        logging.getLogger(__name__).info(
            "Published board to ledger: inserted=%d, duplicate=%d", inserted, duplicate
        )
    except Exception as error:
        import logging
        logging.getLogger(__name__).warning("Failed to publish board to ledger: %s", error)
    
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


_CELL_VIEW_KEYS = (
    "segment",
    "market",
    "availability",
    "decision",
    "bookmaker",
    "book_class",
    "line",
    "american_price",
    "sharp_bookmaker",
    "sharp_line",
    "sharp_american_price",
    "square_bookmaker",
    "square_line",
    "square_american_price",
    "sharp_square_status",
    "sharp_square_line_delta",
    "sharp_square_price_delta",
    "sharp_book_count",
    "square_book_count",
    "clv",
    "clv_unavailable_reason",
    "reason",
)


def _sharp_square_summary(cells: list[dict[str, Any]]) -> dict[str, Any]:
    compared = 0
    line_disagree = 0
    sharp_only = 0
    square_only = 0
    for cell in cells:
        status = cell.get("sharp_square_status")
        if status == "sharp_vs_square":
            compared += 1
            delta = cell.get("sharp_square_line_delta")
            if delta not in (None, 0, 0.0):
                line_disagree += 1
        elif status == "sharp_only":
            sharp_only += 1
        elif status == "square_only":
            square_only += 1
    return {
        "cells_compared": compared,
        "cells_line_disagree": line_disagree,
        "cells_sharp_only": sharp_only,
        "cells_square_only": square_only,
        "note": "diagnostic prior; does not change PASS",
    }


def _captured_game_ids(capture: Any) -> frozenset[str]:
    """Game ids captured in this run. Reads ``game_ids`` (current) or ``game_id`` (boards
    persisted before multi-event capture); both shapes exist in hosted blob storage."""
    if not isinstance(capture, dict):
        return frozenset()
    ids = capture.get("game_ids")
    if isinstance(ids, list):
        return frozenset(value for value in ids if isinstance(value, str))
    single = capture.get("game_id")
    return frozenset({single}) if isinstance(single, str) else frozenset()


def public_board_view(
    payload: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    max_board_age_hours: int | None = None,
) -> dict[str, Any]:
    """Compact hosted view. Full cells only for games captured in this run.

    Freshness is reported explicitly so a board that stopped refreshing is never
    indistinguishable from a current one. ``freshness`` is ``"FRESH"``, ``"STALE"``, or
    ``"UNKNOWN"`` (no ``generated_at_utc`` on the artifact, or no threshold supplied).
    """
    capture = payload.get("capture")
    captured_game_ids = _captured_game_ids(capture)
    games_in = payload.get("games")
    games = games_in if isinstance(games_in, list) else []
    quoted_cell_games = 0
    full_15_union_count = 0
    quoted_games: list[dict[str, Any]] = []
    captured_cells: list[dict[str, Any]] = []
    for entry in games:
        if not isinstance(entry, dict):
            continue
        quoted = entry.get("quoted_cell_count", 0)
        if not isinstance(quoted, int):
            quoted = 0
        if quoted > 0:
            quoted_cell_games += 1
        if quoted == 15:
            full_15_union_count += 1
        game_obj = entry.get("game")
        game = game_obj if isinstance(game_obj, dict) else {}
        game_id = game.get("game_id")
        is_captured = isinstance(game_id, str) and game_id in captured_game_ids
        include = quoted > 0 or is_captured
        if not include:
            continue
        summary: dict[str, Any] = {
            "game_id": game_id,
            "week": game.get("week"),
            "kickoff_utc": game.get("kickoff_utc"),
            "home_team_id": game.get("home_team_id"),
            "away_team_id": game.get("away_team_id"),
            "quoted_cell_count": quoted,
            "captured_this_run": is_captured,
        }
        if is_captured:
            cells_in = entry.get("cells")
            cells: list[dict[str, Any]] = []
            if isinstance(cells_in, list):
                for cell in cells_in:
                    if isinstance(cell, dict):
                        cells.append({key: cell.get(key) for key in _CELL_VIEW_KEYS})
            summary["cells"] = cells
            summary["sharp_square"] = _sharp_square_summary(cells)
            captured_cells.extend(cells)
        quoted_games.append(summary)
    coverage_in = payload.get("coverage_matrix")
    coverage_src = coverage_in if isinstance(coverage_in, dict) else {}
    generated_at_utc, board_age_seconds, freshness = _board_freshness(
        payload.get("generated_at_utc"), now_utc=now_utc, max_age_hours=max_board_age_hours
    )
    return {
        "status": "AVAILABLE",
        "freshness": freshness,
        "generated_at_utc": generated_at_utc,
        "board_age_seconds": board_age_seconds,
        "max_board_age_hours": max_board_age_hours,
        "staking_policy": payload.get("staking_policy", "PASS"),
        "model_version": payload.get("model_version"),
        "run_id": payload.get("run_id"),
        "season": payload.get("season"),
        "game_count": payload.get("game_count"),
        "board_sha256": payload.get("board_sha256"),
        "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
        "capture": capture if isinstance(capture, dict) else None,
        "quoted_cell_games": quoted_cell_games,
        "full_15_union_count": full_15_union_count,
        "coverage": {
            "observation_count": coverage_src.get("observation_count"),
            "book_count": coverage_src.get("book_count"),
            "full_15_book_game_count": coverage_src.get("full_15_book_game_count"),
            "max_quoted_cells_by_book": coverage_src.get("max_quoted_cells_by_book"),
            "max_quoted_cells_union": coverage_src.get("max_quoted_cells_union"),
        },
        "sharp_square": _sharp_square_summary(captured_cells),
        "quoted_games": quoted_games,
    }


def _board_freshness(
    generated_at: Any,
    *,
    now_utc: datetime | None,
    max_age_hours: int | None,
) -> tuple[str | None, int | None, str]:
    if not isinstance(generated_at, str):
        return None, None, "UNKNOWN"
    try:
        generated = datetime.fromisoformat(generated_at)
    except ValueError:
        return generated_at, None, "UNKNOWN"
    if generated.utcoffset() is None:
        return generated_at, None, "UNKNOWN"
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    age_seconds = int((now - generated.astimezone(UTC)).total_seconds())
    if max_age_hours is None:
        return generated_at, age_seconds, "UNKNOWN"
    stale = age_seconds > max_age_hours * 3600
    return generated_at, age_seconds, "STALE" if stale else "FRESH"


def load_latest_board(data_dir: Path) -> dict[str, Any] | None:
    latest = data_dir / "predictions" / "latest.json"
    if not latest.is_file():
        return None
    loaded = json.loads(latest.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return None
    return loaded
