from types import SimpleNamespace
from typing import Any

from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.pipeline.source_coverage import (
    build_coverage_index,
    game_source_coverage,
    publish_prediction_confidence,
)


def _game(week: int, *, complete: bool = False) -> GameRow:
    return GameRow(
        game_id=str(week),
        season=2026,
        week=week,
        home="LA",
        away="BUF",
        home_score=20 if complete else None,
        away_score=17 if complete else None,
    )


def test_team_coverage_handles_bye_and_lagging_source() -> None:
    played = [_game(12, complete=True)]
    pbp = [
        SimpleNamespace(season=2026, week=12, offense="LAR", plays=55),
        SimpleNamespace(season=2026, week=14, offense="BUF", plays=55),
    ]
    snaps = [
        SimpleNamespace(season=2026, week=12, team=team, share=0.8)
        for team in ("LA", "BUF")
    ]
    result = game_source_coverage(_game(14), build_coverage_index(played, pbp, snaps, 2026))
    assert result["status"] == "LAGGING"
    assert result["teams"]["home"]["sources"]["pbp"]["status"] == "CURRENT"
    assert result["teams"]["away"]["sources"]["pbp"]["status"] == "LAGGING"


def test_missing_expected_prior_week_is_unknown() -> None:
    result = game_source_coverage(_game(1), build_coverage_index([], [], [], 2026))
    assert result["status"] == "UNKNOWN"


def test_prediction_confidence_is_not_market_edge() -> None:
    preview: dict[str, Any] = {
        "home_win_prob": 0.72,
        "segments": {"1H": {"home_win_prob": 0.95, "stats_home_win_prob": 0.59}},
    }
    prediction = {"source_coverage": {"status": "LAGGING"}}
    publish_prediction_confidence(preview, prediction)
    fg = preview["prediction_confidence"]
    half = preview["segments"]["1H"]["prediction_confidence"]
    assert fg["stats_home_win_probability"] == 0.72
    assert half["stats_home_win_probability"] == 0.59
    assert fg["reliability_grade"] is None
    assert fg["data_status"] == "DEGRADED"
