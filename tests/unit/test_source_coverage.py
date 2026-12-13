from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.pipeline.source_coverage import (
    build_coverage_index,
    completed_stat_rows,
    completed_team_keys,
    game_source_coverage,
    injury_team_coverage,
    publish_prediction_confidence,
    retrieval_provenance,
    source_coverage_summary,
    weather_freshness,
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


def test_retrieval_timestamp_is_not_provider_publish_timestamp() -> None:
    now = datetime(2026, 12, 13, 18, tzinfo=UTC)
    result = retrieval_provenance(now - timedelta(minutes=20), now)
    assert result["age_seconds"] == 1200
    assert result["provider_published_at_utc"] is None
    assert retrieval_provenance(None, now)["age_seconds"] is None


def test_weather_freshness_rejects_unknown_and_future_timestamps() -> None:
    now = datetime(2026, 12, 13, 18, tzinfo=UTC)
    weather = {"source": "virtual_crossing_forecast"}
    assert weather_freshness(weather, now)["status"] == "UNKNOWN"
    weather["ingested_at_utc"] = (now + timedelta(minutes=1)).isoformat()
    assert weather_freshness(weather, now)["status"] == "UNKNOWN"
    weather["ingested_at_utc"] = (now - timedelta(hours=6)).isoformat()
    assert weather_freshness(weather, now)["status"] == "FRESH"
    weather["ingested_at_utc"] = (now - timedelta(hours=7)).isoformat()
    assert weather_freshness(weather, now)["status"] == "STALE"


def test_stale_outdoor_weather_degrades_data_status() -> None:
    preview: dict[str, Any] = {"home_win_prob": 0.72, "weather_integrity_status": "AVAILABLE"}
    prediction = {
        "source_coverage": {"status": "CURRENT"},
        "weather_freshness": {"status": "STALE"},
        "availability_input": {"injury_report": True},
    }
    publish_prediction_confidence(preview, prediction)
    assert preview["prediction_confidence"]["data_status"] == "DEGRADED"


def test_source_summary_distinguishes_unknown_from_current() -> None:
    result = source_coverage_summary([
        {"game": {"game_id": "one"}, "prediction": {"source_coverage": {"status": "LAGGING"}}},
        {"game": {"game_id": "two"}, "prediction": None},
    ])
    assert result["prior_week_coverage_counts"] == {"CURRENT": 0, "LAGGING": 1, "UNKNOWN": 1}
    assert result["lagging_game_ids"] == ["one"]


def test_injury_coverage_is_team_and_week_specific() -> None:
    rows = [
        SimpleNamespace(season=2026, week=13, team_id="BUF"),
        SimpleNamespace(season=2026, week=14, team="LAR"),
    ]
    result = injury_team_coverage(_game(14), rows)
    assert result["home"]["status"] == "ROWS_PRESENT"
    assert result["away"]["status"] == "UNKNOWN"


def test_only_completed_current_season_stats_enter_future_week_projection() -> None:
    completed = completed_team_keys([_game(12, complete=True), _game(13)], 2026)
    rows = [
        SimpleNamespace(season=2025, week=18, team="BUF"),
        SimpleNamespace(season=2026, week=12, team="LAR"),
        SimpleNamespace(season=2026, week=13, team="BUF"),
        SimpleNamespace(season=2027, week=1, team="BUF"),
    ]
    assert completed_stat_rows(rows, 2026, completed) == rows[:2]
    matchup = [
        SimpleNamespace(season=2026, week=12, offense="LA", defense="BUF"),
        SimpleNamespace(season=2026, week=12, offense="LA", defense="KC"),
    ]
    assert completed_stat_rows(
        matchup, 2026, completed, team_field="offense", opponent_field="defense"
    ) == matchup[:1]


def test_freshness_summary_separates_pbp_and_snap_lag() -> None:
    played = [_game(12, complete=True)]
    pbp = [
        SimpleNamespace(season=2026, week=12, offense=team, plays=55)
        for team in ("LA", "BUF")
    ]
    snaps = [SimpleNamespace(season=2026, week=12, team="LA", share=0.8)]
    diagnostic = game_source_coverage(_game(14), build_coverage_index(played, pbp, snaps, 2026))
    result = source_coverage_summary([
        {"game": {"game_id": "one"}, "prediction": {"source_coverage": diagnostic}}
    ])
    assert result["freshness_status"] == "LAGGING"
    assert result["team_source_counts"]["pbp"]["CURRENT"] == 2
    assert result["team_source_counts"]["snaps"]["LAGGING"] == 1
