import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.evaluation.picks import build_today_pick_card, write_today_pick_card
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def _record(game_id: str = "game-1") -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 0, 20, tzinfo=UTC),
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
    assert result.payload["tracking_leans"][0]["decision"] == "LEAN"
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
