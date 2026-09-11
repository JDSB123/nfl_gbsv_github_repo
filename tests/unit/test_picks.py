import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.evaluation.picks import build_today_pick_card, write_today_pick_card
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def _record(
    game_id: str = "game-1",
    scheduled_start_utc: datetime = datetime(2026, 9, 10, 0, 20, tzinfo=UTC),
) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=scheduled_start_utc,
        home_team_id="IND",
        away_team_id="BAL",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 9, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 9, 1, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


def _write_artifacts(data_dir: Path, *, edge_case: str = "lean") -> None:
    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True)
    if edge_case == "lean":
        consensus_home = 0.38
        p_home = 0.53
    else:
        consensus_home = 0.61
        p_home = 0.53
    features = [
        {
            "game_id": "game-1",
            "season": 2026,
            "week": 1,
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "consensus_home_ml": consensus_home,
            "consensus_away_ml": 1 - consensus_home,
            "home_moneyline": 145,
            "away_moneyline": -175,
        }
    ]
    predictions = [
        {
            "game_id": "game-1",
            "target": "home_win",
            "p_calibrated": p_home,
            "model_quality": "candidate_v1",
            "model_feature_family": "context_market_injury_h2h_v2",
            "model_feature_count": 12,
            "clv": float("nan"),
        }
    ]
    (pipeline_dir / "features.json").write_text(json.dumps(features), encoding="utf-8")
    (pipeline_dir / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_emits_tracking_lean(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, edge_case="lean")
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=datetime(2026, 9, 9, 23, 0, tzinfo=UTC),
        lookahead_hours=24,
    )

    assert result.payload["staking_policy"] == "PASS"
    assert result.payload["official_bet_count"] == 0
    assert result.payload["tracking_lean_count"] == 1
    assert result.payload["pick_count"] == 1
    assert result.payload["tracking_leans"][0]["decision"] == "LEAN"
    assert result.payload["picks"][0]["decision"] == "LEAN"
    assert result.payload["tracking_leans"][0]["pick_team_id"] == "IND"
    assert result.payload["tracking_leans"][0]["model_feature_family"] == (
        "context_market_injury_h2h_v2"
    )


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_passes_when_edge_is_negative(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, edge_case="pass")
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=datetime(2026, 9, 9, 23, 0, tzinfo=UTC),
        lookahead_hours=24,
    )

    assert result.payload["tracking_lean_count"] == 0
    assert result.payload["pick_count"] == 0
    assert result.payload["picks"] == []
    assert result.payload["games"][0]["decision"] == "PASS"
    assert result.payload["games"][0]["edge"] < 0


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_write_today_pick_card_writes_strict_json(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, edge_case="lean")
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = write_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=datetime(2026, 9, 9, 23, 0, tzinfo=UTC),
        lookahead_hours=24,
    )

    assert result.artifact_path is not None
    text = result.artifact_path.read_text(encoding="utf-8")
    assert "NaN" not in text
    payload = json.loads(text)
    assert payload["tracking_lean_count"] == 1
    assert payload["pick_count"] == 1
    assert payload["picks"][0]["decision"] == "LEAN"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_expands_lookahead_when_primary_window_has_no_leans(
    mock_schedules: object, tmp_path: Path
) -> None:
    pipeline_dir = tmp_path / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True)
    features = [
        {
            "game_id": "game-near",
            "season": 2026,
            "week": 1,
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "consensus_home_ml": 0.62,
            "consensus_away_ml": 0.38,
            "home_moneyline": -175,
            "away_moneyline": 145,
        },
        {
            "game_id": "game-weekend",
            "season": 2026,
            "week": 1,
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "consensus_home_ml": 0.40,
            "consensus_away_ml": 0.60,
            "home_moneyline": 150,
            "away_moneyline": -180,
        },
    ]
    predictions = [
        {
            "game_id": "game-near",
            "target": "home_win",
            "p_calibrated": 0.53,
            "model_quality": "candidate_v1",
            "model_feature_family": "context_market_injury_h2h_v2",
            "model_feature_count": 12,
            "clv": None,
        },
        {
            "game_id": "game-weekend",
            "target": "home_win",
            "p_calibrated": 0.56,
            "model_quality": "candidate_v1",
            "model_feature_family": "context_market_injury_h2h_v2",
            "model_feature_count": 12,
            "clv": None,
        },
    ]
    (pipeline_dir / "features.json").write_text(json.dumps(features), encoding="utf-8")
    (pipeline_dir / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")

    near = _record(
        game_id="game-near",
        scheduled_start_utc=datetime(2026, 9, 11, 0, 20, tzinfo=UTC),
    )
    weekend = _record(
        game_id="game-weekend",
        scheduled_start_utc=datetime(2026, 9, 12, 20, 20, tzinfo=UTC),
    )
    mock_schedules.return_value.fetch.return_value.records = (near, weekend)  # type: ignore[attr-defined]

    result = build_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=datetime(2026, 9, 10, 23, 0, tzinfo=UTC),
        lookahead_hours=24,
    )

    assert result.payload["lookahead_hours"] == 24
    assert result.payload["effective_lookahead_hours"] == 72
    assert result.payload["lookahead_fallback_applied"] is True
    assert result.payload["tracking_lean_count"] == 1
    assert result.payload["pick_count"] == 1
    assert result.payload["tracking_leans"][0]["game_id"] == "game-weekend"
    assert result.payload["picks"][0]["game_id"] == "game-weekend"
