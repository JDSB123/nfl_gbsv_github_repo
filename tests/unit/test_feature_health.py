import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
from gbsv_nfl.evaluation.stats_card_source import STATS_FAMILY
from gbsv_nfl.models.stats_ensemble import JOINT_PUBLIC_ID
from gbsv_nfl.pipeline import feature_health as fh
from gbsv_nfl.pipeline.board import public_board_view, run_prediction_board
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.settings import Settings

FAMILY = JOINT_PUBLIC_ID


def _entry(
    gid: str,
    *,
    weather: str | None = "virtual_crossing_forecast",
    inj_d: float = 0.4,
    qbs: tuple[str | None, str | None] = ("Bo Nix", "Drew Lock"),
    elo: float | None = -1.2,
    epa: float | None = -0.04,
    model_id: str = FAMILY,
) -> dict[str, Any]:
    return {
        "game": {"game_id": gid},
        "prediction": {
            "model_id": model_id,
            "game_id": gid,
            "weather_input": {"source": weather, "temp": None, "wind": None},
            "components": {
                "elo": {"home_margin": elo},
                "pbp_efficiency": {"epa_matchup": epa},
                "joint": {
                    "qb_names": list(qbs),
                    "missing_sources": [],
                    "features": {"inj_d": inj_d, "elo": elo, "epa_m": epa},
                },
            },
        },
    }


def _health(games: list[dict[str, Any]], roofs: dict[str, str | None]) -> dict[str, Any]:
    return fh.compute_feature_health(games, roofs, board_family=FAMILY)


def test_card_family_matches_board_family() -> None:
    assert STATS_FAMILY == JOINT_PUBLIC_ID


def test_healthy_slate_is_ok() -> None:
    games = [_entry("g1"), _entry("g2", weather=None)]
    health = _health(games, {"g1": "outdoors", "g2": "dome"})
    assert health["status"] == "OK"
    assert health["blocking"] is False
    assert health["alerts"] == []
    # dome game without weather is not an outdoor miss
    assert health["outdoor_game_count"] == 1
    assert health["rates"]["weather_missing_outdoor_rate"] == 0.0
    assert health["inj_d_nonzero_rate"] == 1.0
    assert health["model_family"]["match"] is True
    assert health["model_family"]["card_family"] == STATS_FAMILY


def test_weather_missing_on_most_outdoor_games_alerts() -> None:
    games = [_entry("g1", weather=None), _entry("g2", weather=None), _entry("g3")]
    health = _health(games, {"g1": "outdoors", "g2": "open", "g3": "retractable"})
    assert health["rates"]["weather_missing_outdoor_rate"] == pytest.approx(0.6667)
    assert health["status"] == "DEGRADED"
    assert [a["check"] for a in health["alerts"]] == ["weather_missing_outdoor_rate"]
    assert health["offending_game_ids"]["weather_missing_outdoor"] == ["g1", "g2"]
    assert health["weather_sources"] == {"none": 2, "virtual_crossing_forecast": 1}


def test_weather_exactly_half_missing_does_not_alert() -> None:
    games = [_entry("g1", weather=None), _entry("g2", weather="nflverse_schedule")]
    health = _health(games, {"g1": "outdoors", "g2": "outdoors"})
    assert health["rates"]["weather_missing_outdoor_rate"] == 0.5
    assert health["status"] == "OK"


def test_inj_d_zero_on_most_games_alerts() -> None:
    games = [_entry(f"g{i}", inj_d=0.0) for i in range(9)] + [_entry("g9", inj_d=0.2)]
    health = _health(games, dict.fromkeys((g["game"]["game_id"] for g in games), "dome"))
    assert health["rates"]["inj_d_zero_rate"] == 0.9
    assert health["inj_d_nonzero_rate"] == 0.1
    assert [a["check"] for a in health["alerts"]] == ["inj_d_zero_rate"]


def test_qb_elo_epa_and_joint_gaps_alert() -> None:
    games = [
        _entry("g1", qbs=("Bo Nix", None)),
        _entry("g2", elo=None, qbs=(None, "Drew Lock")),
        _entry("g3", epa=None),
        _entry("g4", model_id="stats_ensemble_v4_avail"),
    ]
    health = _health(games, dict.fromkeys(("g1", "g2", "g3", "g4"), "closed"))
    checks = {a["check"] for a in health["alerts"]}
    assert {
        "qb_unresolved_rate",
        "elo_null_rate",
        "epa_null_rate",
        "joint_missing_rate",
        "model_family_mismatch",
    } <= checks
    assert health["offending_game_ids"]["qb_unresolved"] == ["g1", "g2"]
    assert health["offending_game_ids"]["elo_null"] == ["g2"]
    assert health["offending_game_ids"]["epa_null"] == ["g3"]
    assert health["offending_game_ids"]["joint_missing"] == ["g4"]
    assert health["model_family"]["match"] is False


def test_missing_prediction_counts_as_missing_everything() -> None:
    health = _health([{"game": {"game_id": "g1"}, "prediction": None}], {"g1": "outdoors"})
    assert health["rates"]["weather_missing_outdoor_rate"] == 1.0
    assert health["rates"]["inj_d_zero_rate"] == 1.0
    assert health["rates"]["elo_null_rate"] == 1.0
    assert health["rates"]["joint_missing_rate"] == 1.0
    assert health["status"] == "DEGRADED"


def test_card_family_mismatch_alerts() -> None:
    health = fh.compute_feature_health(
        [_entry("g1")], {"g1": "dome"}, board_family=FAMILY, card_family="market_baseline"
    )
    assert health["model_family"]["match"] is False
    assert health["alerts"][-1]["check"] == "model_family_mismatch"


def test_no_games() -> None:
    health = _health([], {})
    assert health["status"] == "NO_GAMES"
    assert health["rates"]["weather_missing_outdoor_rate"] is None


def test_alert_logs_are_loud_and_tagged(caplog: pytest.LogCaptureFixture) -> None:
    games = [_entry("g1", weather=None, inj_d=0.0)]
    with caplog.at_level(logging.INFO, logger=fh.__name__):
        health = fh.safe_feature_health(games, {"g1": "outdoors"}, board_family=FAMILY, run_id="r1")
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == len(health["alerts"]) == 2
    assert all(fh.ALERT_LOG_TAG in r.getMessage() for r in errors)
    assert "run_id=r1" in errors[0].getMessage()


def test_ok_logs_info(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=fh.__name__):
        fh.safe_feature_health([_entry("g1")], {"g1": "dome"}, board_family=FAMILY)
    assert any(fh.OK_LOG_TAG in r.getMessage() for r in caplog.records)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_guard_failure_never_raises(caplog: pytest.LogCaptureFixture) -> None:
    with patch.object(fh, "compute_feature_health", side_effect=RuntimeError("boom")):
        health = fh.safe_feature_health([_entry("g1")], {}, board_family=FAMILY)
    assert health["status"] == "ERROR"
    assert health["blocking"] is False
    assert any(fh.ALERT_LOG_TAG in r.getMessage() for r in caplog.records)


def test_garbage_rows_do_not_raise() -> None:
    games: list[Any] = [
        {"game": None, "prediction": "x"},
        {"game": {"game_id": "g2"}, "prediction": {"components": {"joint": {"features": 3}}}},
    ]
    health = _health(games, {})
    assert health["game_count"] == 2
    assert health["status"] == "DEGRADED"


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


def _board(tmp_path: Path) -> dict[str, Any]:
    settings = Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None)
    with patch("gbsv_nfl.pipeline.board.NflverseSchedules") as mock_schedules:
        mock_schedules.return_value.fetch.return_value = SimpleNamespace(
            records=(_record(_game()),)
        )
        run_prediction_board(
            settings, 2026, capture_limit=0, now_utc=datetime(2026, 8, 31, 16, tzinfo=UTC)
        )
    data: dict[str, Any] = json.loads(
        (tmp_path / "predictions" / "latest.json").read_text(encoding="utf-8")
    )
    return data


def test_board_writes_feature_health_into_latest_json(tmp_path: Path) -> None:
    board = _board(tmp_path)
    health = board["feature_health"]
    assert health["version"] == fh.FEATURE_HEALTH_VERSION
    assert health["model_id"] == board["primary_output"] == FAMILY
    assert health["blocking"] is False
    assert health["game_count"] == board["game_count"] == 1
    assert health["outdoor_game_count"] == 1
    assert public_board_view(board)["feature_health"] == health


def test_board_still_publishes_when_guard_crashes(tmp_path: Path) -> None:
    with patch.object(fh, "compute_feature_health", side_effect=RuntimeError("boom")):
        board = _board(tmp_path)
    assert board["feature_health"]["status"] == "ERROR"
    assert board["game_count"] == 1
    assert len(board["board_sha256"]) == 64


def test_inj_d_zero_rate_ignores_weeks_without_injury_report() -> None:
    # Week-7 Sunday board: week 7 has a report (non-zero), weeks 8-9 do not (zero, expected).
    games = [_entry(f"w7_{i}", inj_d=0.3) for i in range(4)] + [_entry("w7_zero", inj_d=0.0)]
    future = [_entry(f"w8_{i}", inj_d=0.0) for i in range(5)]
    for g in games:
        g["prediction"]["availability_input"] = {"injury_report": True}
    for g in future:
        g["prediction"]["availability_input"] = {"injury_report": False}
    allg = games + future
    health = _health(allg, dict.fromkeys((g["game"]["game_id"] for g in allg), "dome"))
    assert health["rates"]["inj_d_zero_rate"] == 0.2
    assert health["counts"]["inj_d_no_report"] == 5
    assert health["counts"]["inj_d_zero"] == 1
    assert "inj_d_zero_rate" not in [a["check"] for a in health["alerts"]]


def test_inj_d_unknown_report_status_still_counts() -> None:
    games = [_entry("a", inj_d=0.0), _entry("b", inj_d=0.0)]
    games[0]["prediction"]["availability_input"] = {"injury_report": None}
    health = _health(games, {"a": "dome", "b": "dome"})
    assert health["rates"]["inj_d_zero_rate"] == 1.0
    assert health["counts"]["inj_d_no_report"] == 0
