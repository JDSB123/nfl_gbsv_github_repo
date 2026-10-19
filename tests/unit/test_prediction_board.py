import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME, Market, Segment
from gbsv_nfl.domain.models import (
    CanonicalGame,
    GameStatus,
    OddsObservation,
    ProviderEventMapping,
)
from gbsv_nfl.evaluation.coverage_matrix import build_coverage_matrix
from gbsv_nfl.evaluation.grading import GradeResult, grade_board
from gbsv_nfl.evaluation.policy import MODEL_VERSION, locked_family, staking_allowed
from gbsv_nfl.evaluation.predictions import build_prediction_cells
from gbsv_nfl.pipeline.board import run_prediction_board
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.settings import Settings


def _game() -> CanonicalGame:
    return CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 20, 20, tzinfo=UTC),
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
    )


def _record(game: CanonicalGame) -> NflverseScheduleRecord:
    kickoff = game.scheduled_start_utc
    return NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            provider="test",
            provider_event_id="test-1",
            game_id=game.game_id,
            first_seen_at_utc=kickoff,
            last_seen_at_utc=kickoff,
            method="test",
            confidence=1.0,
        ),
        venue_observation=VenueRoofObservation(
            "venue-1", "test", "test", "test", RoofType.OUTDOORS, game.game_id, kickoff
        ),
        source_gameday="2026-09-10",
        source_gametime="20:20",
        source_timezone="America/New_York",
        is_neutral_site=False,
        home_rest=7,
        away_rest=7,
        div_game=False,
        surface="Turf",
        home_score=None,
        away_score=None,
        home_moneyline=None,
        away_moneyline=None,
        spread_line=None,
        total_line=None,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )


def _quote() -> OddsObservation:
    return OddsObservation(
        observation_id="obs-1",
        game_id="game-1",
        provider="test-provider",
        provider_event_id="event-1",
        bookmaker="pinnacle",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        side="Seattle Seahawks",
        line=None,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=0.5235602094,
        provider_timestamp_utc=datetime(2026, 8, 30, 15, tzinfo=UTC),
        ingested_at_utc=datetime(2026, 8, 30, 15, 1, tzinfo=UTC),
        is_live=False,
        raw_payload_ref="raw-1",
    )


def test_locked_families_and_staking_gate() -> None:
    assert locked_family(Segment.FULL_GAME, Market.MONEYLINE) == "blend"
    assert locked_family(Segment.FIRST_HALF, Market.MONEYLINE) == "market_implied"
    assert locked_family(Segment.FIRST_QUARTER, Market.MONEYLINE) == "unavailable"
    assert locked_family(Segment.FULL_GAME, Market.HOME_TEAM_TOTAL) == "unavailable"
    assert not staking_allowed(beat_close_rate=0.478, sample_n=92)
    assert staking_allowed(beat_close_rate=0.51, sample_n=92)


def test_prediction_cells_always_fifteen() -> None:
    as_of = datetime(2026, 8, 31, tzinfo=UTC)
    away = _quote().model_copy(
        update={"observation_id": "obs-away", "side": "New England Patriots"}
    )
    cells = build_prediction_cells(_game(), (_quote(), away), as_of_utc=as_of)
    assert len(cells) == EXPECTED_CELLS_PER_GAME
    assert {cell.decision.value for cell in cells} <= {"PASS", "UNAVAILABLE"}
    fg_ml = next(
        cell
        for cell in cells
        if cell.segment is Segment.FULL_GAME and cell.market is Market.MONEYLINE
    )
    assert fg_ml.availability.value == "AVAILABLE"
    assert fg_ml.model_family == "blend"
    assert fg_ml.model_version == MODEL_VERSION
    assert fg_ml.clv is None
    assert fg_ml.p_model is None


def test_prediction_board_rejects_late_ingested_quote() -> None:
    late = _quote().model_copy(
        update={"ingested_at_utc": datetime(2026, 9, 1, 12, tzinfo=UTC)}
    )

    cells = build_prediction_cells(
        _game(),
        (late,),
        as_of_utc=datetime(2026, 8, 31, tzinfo=UTC),
    )

    fg_ml = next(
        cell
        for cell in cells
        if cell.segment is Segment.FULL_GAME and cell.market is Market.MONEYLINE
    )
    assert fg_ml.availability.value == "UNAVAILABLE"
    assert fg_ml.quote_timestamp_utc is None
    assert fg_ml.sharp_square_status == "unavailable"


def test_grade_uses_period_scores_not_fg_for_1h() -> None:
    cells = build_prediction_cells(_game(), (), as_of_utc=datetime(2026, 8, 31, tzinfo=UTC))
    grades = grade_board(cells, fg_home=28, fg_away=10, h1_home=7, h1_away=10)
    h1_ml = next(
        grade
        for grade in grades
        if grade.segment is Segment.FIRST_HALF and grade.market is Market.MONEYLINE
    )
    fg_ml = next(
        grade
        for grade in grades
        if grade.segment is Segment.FULL_GAME and grade.market is Market.MONEYLINE
    )
    q1_ml = next(
        grade
        for grade in grades
        if grade.segment is Segment.FIRST_QUARTER and grade.market is Market.MONEYLINE
    )
    assert h1_ml.grade is GradeResult.LOSS
    assert fg_ml.grade is GradeResult.WIN
    assert q1_ml.grade is GradeResult.UNGRADED


def test_coverage_matrix_does_not_treat_union_as_book_complete() -> None:
    second = _quote().model_copy(
        update={
            "observation_id": "obs-2",
            "bookmaker": "fanduel",
            "segment": Segment.FIRST_HALF,
            "market": Market.TOTAL,
            "line": 23.5,
        }
    )
    matrix = build_coverage_matrix((_quote(), second), (_game(),))
    assert matrix.full_15_book_game_count == 0
    assert matrix.max_quoted_cells_by_book == 1
    assert matrix.max_quoted_cells_union == 2
    assert len(matrix.rows) == 30


@pytest.fixture
def board_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Artifact tests exercise the board writer with explicit absent optional inputs."""
    monkeypatch.setattr("gbsv_nfl.pipeline.board._stats_ensemble_predictions", lambda *a, **k: {})
    monkeypatch.setattr("gbsv_nfl.pipeline.board._forecast_picks", lambda *a, **k: {})
    for module in ("rec_yds_over", "solo_tackles_under", "tackles_assists_under"):
        monkeypatch.setattr(f"gbsv_nfl.props.{module}.publish_and_grade", lambda *a, **k: {})


def test_board_job_writes_hashed_artifact(tmp_path: Path, board_sources: None) -> None:
    game = _game()
    settings = Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None, store_backend="sqlite")
    with patch("gbsv_nfl.pipeline.board.NflverseSchedules") as mock_schedules:
        mock_schedules.return_value.fetch.return_value = SimpleNamespace(records=(_record(game),))
        result = run_prediction_board(
            settings,
            2026,
            capture_limit=0,
            now_utc=datetime(2026, 8, 31, 16, tzinfo=UTC),
        )
    assert result.game_count == 1
    assert result.cell_count == 15
    assert result.model_version == MODEL_VERSION
    out = Path(result.output_dir)
    assert (out / "board.json").is_file()
    assert (tmp_path / "predictions" / "latest.json").is_file()
    assert len(result.board_sha256) == 64


def test_board_job_rejects_unapproved_staking_override(
    tmp_path: Path, board_sources: None
) -> None:
    game = _game()
    settings = Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None, store_backend="sqlite")
    with patch("gbsv_nfl.pipeline.board.NflverseSchedules") as mock_schedules:
        mock_schedules.return_value.fetch.return_value = SimpleNamespace(records=(_record(game),))
        result = run_prediction_board(
            settings,
            2026,
            capture_limit=0,
            now_utc=datetime(2026, 8, 31, 16, tzinfo=UTC),
            unlock_staking=True,
        )

    board = json.loads((Path(result.output_dir) / "board.json").read_text(encoding="utf-8"))
    assert board["staking_policy"] == "PASS"
    assert board["staking_override_requested"] is True
    assert board["staking_override_status"] == ("REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE")
