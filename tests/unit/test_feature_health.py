import json
import logging
from dataclasses import replace
from datetime import UTC, datetime, timedelta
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
from gbsv_nfl.pipeline.forecast_weather import MAX_LEAD
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.settings import Settings

FAMILY = JOINT_PUBLIC_ID
BOARD_GENERATED_AT = datetime(2026, 10, 12, 12, 0, tzinfo=UTC)
IN_WINDOW_KICKOFF = BOARD_GENERATED_AT + timedelta(days=3)
OUTSIDE_WINDOW_KICKOFF = BOARD_GENERATED_AT + MAX_LEAD + timedelta(days=1)


def _entry(
    gid: str,
    *,
    weather: str | None = "virtual_crossing_forecast",
    inj_d: float = 0.4,
    qbs: tuple[str | None, str | None] = ("Bo Nix", "Drew Lock"),
    elo: float | None = -1.2,
    epa: float | None = -0.04,
    model_id: str = FAMILY,
    kickoff_utc: datetime | str | None = IN_WINDOW_KICKOFF,
) -> dict[str, Any]:
    if isinstance(kickoff_utc, datetime):
        kickoff_value: str | None = kickoff_utc.isoformat()
    else:
        kickoff_value = kickoff_utc
    return {
        "game": {"game_id": gid, "kickoff_utc": kickoff_value},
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


def _health(
    games: list[dict[str, Any]],
    roofs: dict[str, str | None],
    *,
    generated_at_utc: datetime | str | None = BOARD_GENERATED_AT,
) -> dict[str, Any]:
    return fh.compute_feature_health(
        games, roofs, board_family=FAMILY, generated_at_utc=generated_at_utc
    )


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
    assert health["outdoor_in_forecast_window_count"] == 1
    assert health["counts"]["weather_excluded_outside_forecast_window"] == 0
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


def test_weather_missing_ignores_outdoor_games_outside_forecast_window() -> None:
    # Three outdoor games missing weather: two outside the 7-day window, one inside.
    # Without the window filter this would alert (2/3 > 0.5); with it, only the
    # in-window miss counts (1/1) and excluded games are reported separately.
    games = [
        _entry("far1", weather=None, kickoff_utc=OUTSIDE_WINDOW_KICKOFF),
        _entry("far2", weather=None, kickoff_utc=OUTSIDE_WINDOW_KICKOFF + timedelta(days=2)),
        _entry("near", weather=None, kickoff_utc=IN_WINDOW_KICKOFF),
        _entry("dome", weather=None, kickoff_utc=IN_WINDOW_KICKOFF),
    ]
    health = _health(
        games, {"far1": "outdoors", "far2": "open", "near": "outdoors", "dome": "dome"}
    )
    assert health["outdoor_game_count"] == 3
    assert health["outdoor_in_forecast_window_count"] == 1
    assert health["counts"]["weather_excluded_outside_forecast_window"] == 2
    assert health["counts"]["weather_missing_outdoor"] == 1
    assert health["rates"]["weather_missing_outdoor_rate"] == 1.0
    assert health["offending_game_ids"]["weather_missing_outdoor"] == ["near"]
    assert health["weather_sources"] == {"none": 1}
    assert [a["check"] for a in health["alerts"]] == ["weather_missing_outdoor_rate"]


def test_weather_outside_window_does_not_inflate_missing_rate() -> None:
    # In-window outdoor games all have weather; outside-window outdoor games do not.
    # Rate must stay 0 and status OK; excluded count still reported.
    games = [
        _entry("ok1"),
        _entry("ok2"),
        _entry("far", weather=None, kickoff_utc=OUTSIDE_WINDOW_KICKOFF),
    ]
    health = _health(games, {"ok1": "outdoors", "ok2": "outdoors", "far": "outdoors"})
    assert health["rates"]["weather_missing_outdoor_rate"] == 0.0
    assert health["counts"]["weather_excluded_outside_forecast_window"] == 1
    assert health["outdoor_in_forecast_window_count"] == 2
    assert health["status"] == "OK"
    assert "weather_missing_outdoor" not in health["offending_game_ids"]


def test_weather_excludes_when_kickoff_or_generated_at_missing() -> None:
    games = [
        _entry("no_kick", weather=None, kickoff_utc=None),
        _entry("has_kick", weather=None),
    ]
    health = _health(games, {"no_kick": "outdoors", "has_kick": "outdoors"})
    assert health["counts"]["weather_excluded_outside_forecast_window"] == 1
    assert health["outdoor_in_forecast_window_count"] == 1
    assert health["counts"]["weather_missing_outdoor"] == 1

    no_gen = _health([_entry("g1", weather=None)], {"g1": "outdoors"}, generated_at_utc=None)
    assert no_gen["outdoor_game_count"] == 1
    assert no_gen["outdoor_in_forecast_window_count"] == 0
    assert no_gen["counts"]["weather_excluded_outside_forecast_window"] == 1
    assert no_gen["rates"]["weather_missing_outdoor_rate"] is None


def test_weather_window_matches_pick_forecast_bounds() -> None:
    # Exactly at MAX_LEAD is still in window; past kickoff or beyond MAX_LEAD is not.
    at_edge = BOARD_GENERATED_AT + MAX_LEAD
    past = BOARD_GENERATED_AT - timedelta(hours=1)
    beyond = BOARD_GENERATED_AT + MAX_LEAD + timedelta(seconds=1)
    games = [
        _entry("edge", weather=None, kickoff_utc=at_edge),
        _entry("past", weather=None, kickoff_utc=past),
        _entry("beyond", weather=None, kickoff_utc=beyond),
    ]
    health = _health(games, dict.fromkeys(("edge", "past", "beyond"), "outdoors"))
    assert health["outdoor_in_forecast_window_count"] == 1
    assert health["counts"]["weather_excluded_outside_forecast_window"] == 2
    assert health["offending_game_ids"]["weather_missing_outdoor"] == ["edge"]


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
    health = _health(
        [
            {
                "game": {"game_id": "g1", "kickoff_utc": IN_WINDOW_KICKOFF.isoformat()},
                "prediction": None,
            }
        ],
        {"g1": "outdoors"},
    )
    assert health["rates"]["weather_missing_outdoor_rate"] == 1.0
    assert health["rates"]["inj_d_zero_rate"] == 1.0
    assert health["rates"]["elo_null_rate"] == 1.0
    assert health["rates"]["joint_missing_rate"] == 1.0
    assert health["status"] == "DEGRADED"


def test_card_family_mismatch_alerts() -> None:
    health = fh.compute_feature_health(
        [_entry("g1")],
        {"g1": "dome"},
        board_family=FAMILY,
        card_family="market_baseline",
        generated_at_utc=BOARD_GENERATED_AT,
    )
    assert health["model_family"]["match"] is False
    assert health["alerts"][-1]["check"] == "model_family_mismatch"


def test_no_games() -> None:
    health = _health([], {})
    assert health["status"] == "NO_GAMES"
    assert health["rates"]["weather_missing_outdoor_rate"] is None
    assert health["counts"]["weather_excluded_outside_forecast_window"] == 0


def test_alert_logs_are_loud_and_tagged(caplog: pytest.LogCaptureFixture) -> None:
    games = [_entry("g1", weather=None, inj_d=0.0)]
    with caplog.at_level(logging.INFO, logger=fh.__name__):
        health = fh.safe_feature_health(
            games,
            {"g1": "outdoors"},
            board_family=FAMILY,
            run_id="r1",
            generated_at_utc=BOARD_GENERATED_AT,
        )
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == len(health["alerts"]) == 2
    assert all(fh.ALERT_LOG_TAG in r.getMessage() for r in errors)
    assert "run_id=r1" in errors[0].getMessage()


def test_ok_logs_info(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=fh.__name__):
        fh.safe_feature_health(
            [_entry("g1")],
            {"g1": "dome"},
            board_family=FAMILY,
            generated_at_utc=BOARD_GENERATED_AT,
        )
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


def _board(
    tmp_path: Path, *, history: tuple[NflverseScheduleRecord, ...] = ()
) -> dict[str, Any]:
    # Exercise the real board and health guard with explicitly empty optional inputs.
    # Provider parsing and model fitting have separate tests; this fixture must not
    # download multi-season history or depend on the machine's storage configuration.
    settings = Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None, store_backend="sqlite")
    with (
        patch("gbsv_nfl.pipeline.board.NflverseSchedules") as mock_schedules,
        patch(
            "gbsv_nfl.pipeline.board.NflversePbpEfficiency.fetch_all",
            return_value=((), (), ()),
        ) as mock_pbp,
        patch("gbsv_nfl.pipeline.board.NflversePbpEfficiency.segment_rows", return_value=[]),
        patch("gbsv_nfl.pipeline.board.NflverseQbContext") as mock_qb,
        patch("gbsv_nfl.pipeline.board.NflverseInjuries.fetch", return_value=()) as mock_injuries,
        patch("gbsv_nfl.pipeline.board.NflverseSnapCounts.fetch", return_value=()) as mock_snaps,
        patch("gbsv_nfl.storage.blob_sync.open_container", return_value=None),
        patch("gbsv_nfl.pipeline.board.load_snapshot", return_value=[]),
        patch(
            "gbsv_nfl.props.rec_yds_over.publish_and_grade",
            side_effect=AssertionError("game board called a receiving prop forecaster"),
        ) as mock_rec_props,
        patch(
            "gbsv_nfl.props.solo_tackles_under.publish_and_grade",
            side_effect=AssertionError("game board called a solo-tackle prop forecaster"),
        ) as mock_solo_props,
        patch(
            "gbsv_nfl.props.tackles_assists_under.publish_and_grade",
            side_effect=AssertionError("game board called a tackle-assist prop forecaster"),
        ) as mock_ta_props,
        patch(
            "httpx.Client.send", side_effect=AssertionError("health fixture made an HTTP call")
        ) as mock_http,
    ):
        mock_schedules.return_value.fetch.side_effect = lambda season: SimpleNamespace(
            records=(_record(_game()),) if season == 2026 else history if season == 2025 else ()
        )
        context = mock_qb.return_value
        context.qbr.return_value = ()
        context.ngs.return_value = ()
        context.depth.return_value = ()
        context.depth_qbs.return_value = {}
        context.espn_qb_out.return_value = {}
        context.espn_injury_report.return_value = ()
        run_prediction_board(
            settings, 2026, capture_limit=0, now_utc=datetime(2026, 8, 31, 16, tzinfo=UTC)
        )
        # Board's optional-provider guards swallow failures, so assert after the run
        # as well as failing at the transport boundary if a new fetch path is added.
        mock_http.assert_not_called()
        for prop_publisher in (mock_rec_props, mock_solo_props, mock_ta_props):
            prop_publisher.assert_not_called()
        for stats_provider in (mock_pbp, mock_injuries, mock_snaps):
            stats_provider.assert_called()
        for method in ("qbr", "ngs", "depth", "depth_qbs", "espn_qb_out"):
            getattr(context, method).assert_called()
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
    # Board now is 2026-08-31; kickoff is 2026-09-10 (~10 days) -> outside 7-day window.
    assert health["outdoor_in_forecast_window_count"] == 0
    assert health["counts"]["weather_excluded_outside_forecast_window"] == 1
    assert health["rates"]["weather_missing_outdoor_rate"] is None
    assert public_board_view(board)["feature_health"] == health


def test_default_board_uses_player_stats_and_preserves_manual_prop_history(
    tmp_path: Path,
) -> None:
    history = tmp_path / "props" / "solo_tackles_under" / "ledger_2025.json"
    history.parent.mkdir(parents=True)
    history_bytes = b'{"test_only": "retained manual research history"}\n'
    history.write_bytes(history_bytes)

    prior_game = _game().model_copy(
        update={
            "game_id": "test-only-prior-game",
            "season": 2025,
            "scheduled_start_utc": datetime(2025, 9, 10, 20, 20, tzinfo=UTC),
            "status": GameStatus.FINAL,
        }
    )
    prior_record = replace(_record(prior_game), home_score=24, away_score=21)
    board = _board(tmp_path, history=(prior_record,))

    assert "player_props" not in board
    assert board["game_count"] == 1
    game = board["games"][0]
    assert len(game["cells"]) == 15
    assert len({(cell["segment"], cell["market"]) for cell in game["cells"]}) == 15
    assert game["prediction"] is not None
    assert game["prediction"]["market_inputs_used"] is False
    assert board["primary_output"] == FAMILY
    assert board["capture"] is None
    assert board["staking_policy"] == "PASS"
    assert history.read_bytes() == history_bytes
    assert list((tmp_path / "props").rglob("*.json")) == [history]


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




def test_feature_health_alerts_when_qb_unavailable() -> None:
    game = _entry("known-out")
    game["prediction"]["components"]["joint"]["qb_blockers"] = [
        "PHI: unavailable QB has no cleared replacement"
    ]
    health = _health([game], {"known-out": "dome"})
    assert health["status"] == "DEGRADED"
    assert health["counts"]["qb_blocked"] == 1
    assert health["rates"]["qb_blocked_rate"] == 1.0
    assert health["offending_game_ids"]["qb_blocked"] == ["known-out"]
    assert health["qb_name_check"] == "presence_only_not_confirmed_starter"


def test_board_blocks_unresolved_qb_without_removing_market_cells() -> None:
    from gbsv_nfl.pipeline.board import _apply_qb_integrity

    entry: dict[str, Any] = {
        "game": {"week": 8},
        "prediction": {
            "components": {
                "joint": {"qb_blockers": ["PHI: unavailable starter"], "qb_source_week": 8}
            }
        },
        "preview": {
            "best_edge_side": "over",
            "best_edge_prob": 0.2,
            "over_edge_prob": 0.2,
            "fire_rating": 5,
            "segments": {"1H": {"over_edge_prob": 0.1, "fire_rating": 4}},
        },
        "cells": [{"edge": 0.3, "expected_value": 0.2, "warnings": []}],
    }
    _apply_qb_integrity(entry)
    assert entry["preview"]["qb_integrity_status"] == "BLOCKED"
    assert entry["preview"]["best_edge_side"] is None
    assert entry["preview"]["over_edge_prob"] is None
    assert entry["preview"]["fire_rating"] is None
    assert entry["preview"]["segments"]["1H"]["over_edge_prob"] is None
    assert entry["cells"][0]["edge"] is None
    assert entry["cells"][0]["warnings"] == ["QB_DATA_QUALITY_BLOCK"]


def test_injury_report_week_uses_started_games_not_future_lookahead() -> None:
    from gbsv_nfl.models.stats_ensemble import GameRow
    from gbsv_nfl.pipeline.board import _injury_report_week

    now = datetime(2026, 11, 2, 12, tzinfo=UTC)
    started: Any = SimpleNamespace(
        game=SimpleNamespace(
            season=2026,
            week=8,
            scheduled_start_utc=datetime(2026, 11, 1, 18, tzinfo=UTC),
        )
    )
    future = [GameRow("week9", 2026, 9, "AAA", "BBB")]
    assert _injury_report_week((started,), future, 2026, now) == 8
    # Before the first kickoff of a season, the next scheduled week is used.
    assert _injury_report_week((), future, 2026, now) == 9



def test_health_logs_specific_blocked_qb_and_weather_game_ids(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = _entry("qb-affected", weather=None)
    second = _entry("weather-affected", weather=None)
    first["prediction"]["components"]["joint"]["qb_blockers"] = [
        "PHI: projected QB conflicts with current depth QB1"
    ]
    with caplog.at_level(logging.ERROR, logger=fh.__name__):
        result = _health(
            [first, second],
            {"qb-affected": "outdoors", "weather-affected": "outdoors"},
        )
        fh.log_feature_health(result, run_id="regression-run")
    assert result["qb_block_reasons"]["qb-affected"] == [
        "PHI: projected QB conflicts with current depth QB1"
    ]
    logs = [record.getMessage() for record in caplog.records]
    assert any(
        "check=qb_blocked_rate" in message and "qb-affected" in message
        for message in logs
    )
    assert any(
        "check=weather_missing_outdoor_rate" in message
        and "weather-affected" in message
        for message in logs
    )



def test_weather_missing_blocks_ungrounded_research_edges() -> None:
    from gbsv_nfl.pipeline.board import _apply_weather_integrity

    now = datetime(2026, 11, 1, 16, tzinfo=UTC)
    entry: dict[str, Any] = {
        "game": {"kickoff_utc": (now + timedelta(hours=3)).isoformat()},
        "prediction": {"weather_input": {"source": None, "temp": None, "wind": None}},
        "preview": {
            "best_edge_side": "over",
            "best_edge_prob": 0.18,
            "fire_rating": 5,
            "segments": {"1H": {"over_edge_prob": 0.13, "fire_rating": 4}},
        },
        "cells": [{"edge": 0.1, "expected_value": 0.07, "warnings": []}],
    }
    _apply_weather_integrity(entry, "outdoors", now)
    assert entry["preview"]["weather_integrity_status"] == "BLOCKED"
    assert entry["preview"]["best_edge_side"] is None
    assert entry["preview"]["fire_rating"] is None
    assert entry["preview"]["segments"]["1H"]["over_edge_prob"] is None
    assert entry["cells"][0]["edge"] is None
    assert entry["cells"][0]["warnings"] == ["WEATHER_DATA_QUALITY_BLOCK"]


def test_weather_indoor_and_complete_forecast_do_not_suppress_signals() -> None:
    from gbsv_nfl.pipeline.board import _apply_weather_integrity

    now = datetime(2026, 11, 1, 16, tzinfo=UTC)
    for roof, weather, status in (
        ("closed", {"source": None, "temp": None, "wind": None}, "NOT_APPLICABLE_INDOOR"),
        ("outdoors", {"source": "virtual_crossing_forecast", "temp": 62, "wind": 12}, "AVAILABLE"),
    ):
        entry: dict[str, Any] = {
            "game": {"kickoff_utc": (now + timedelta(hours=4)).isoformat()},
            "prediction": {"weather_input": weather},
            "preview": {"best_edge_prob": 0.2, "fire_rating": 5, "segments": {}},
            "cells": [{"edge": 0.12, "warnings": []}],
        }
        _apply_weather_integrity(entry, roof, now)
        assert entry["preview"]["weather_integrity_status"] == status
        assert entry["preview"]["best_edge_prob"] == 0.2
        assert entry["cells"][0]["edge"] == 0.12


def test_weather_and_qb_blocks_preserve_both_reasons() -> None:
    from gbsv_nfl.pipeline.board import _apply_weather_integrity

    now = datetime(2026, 11, 1, 16, tzinfo=UTC)
    entry: dict[str, Any] = {
        "game": {"kickoff_utc": (now + timedelta(hours=4)).isoformat()},
        "prediction": {"weather_input": {}},
        "preview": {
            "qb_integrity_status": "BLOCKED",
            "edge_status": "QB_DATA_QUALITY_BLOCK",
            "best_edge_prob": None,
            "segments": {},
        },
        "cells": [{"warnings": ["QB_DATA_QUALITY_BLOCK"]}],
    }
    _apply_weather_integrity(entry, "outdoors", now)
    assert entry["preview"]["edge_status"] == "QB_DATA_QUALITY_BLOCK"
    assert entry["preview"]["weather_integrity_status"] == "BLOCKED"
    assert entry["cells"][0]["warnings"] == [
        "QB_DATA_QUALITY_BLOCK",
        "WEATHER_DATA_QUALITY_BLOCK",
    ]
