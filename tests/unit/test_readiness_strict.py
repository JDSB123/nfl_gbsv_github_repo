import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.readiness_strict import (
    DEFAULT_REQUIRED_PREDICTION_TARGETS,
    ReadinessThresholds,
    evaluate_readiness,
)
from gbsv_nfl.storage.observations import ObservationStore


def _observation(now: datetime) -> OddsObservation:
    return OddsObservation(
        observation_id="strict-o1",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="event-g1",
        bookmaker="book",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        side="IND",
        line=None,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=1 / 1.91,
        provider_timestamp_utc=now,
        ingested_at_utc=now,
        is_live=False,
        raw_payload_ref="raw/test",
    )


STATS_MODEL = "stats_ensemble_v5_joint"


def _write_board(
    data_dir: Path,
    generated: datetime,
    *,
    primary_output: str = STATS_MODEL,
    drop_segment: str | None = None,
    game_model: str = STATS_MODEL,
    games: int = 1,
    drop_segment_games: int | None = None,
) -> None:
    """A TEST_ONLY published board: ``games`` games with FG + 1H + 1Q stats scores.

    ``drop_segment`` removes that segment's scores from the first ``drop_segment_games``
    games (all games when None)."""
    entries = []
    for index in range(games):
        dropped = drop_segment if drop_segment_games is None or index < drop_segment_games else None
        segments = {
            seg: {
                "model_id": "stats_segment_test_only",
                "predicted_home_score": None if seg == dropped else home,
                "predicted_away_score": None if seg == dropped else away,
            }
            for seg, home, away in (("1H", 13.0, 10.0), ("1Q", 6.0, 4.0))
        }
        preview = {
            "model_id": game_model,
            "predicted_home_score": 27.0,
            "predicted_away_score": 21.0,
            "market_inputs_used": False,
            "segments": segments,
        }
        entries.append({"game": {"game_id": f"g{index + 1}"}, "preview": preview})
    board = {
        "primary_output": primary_output,
        "run_id": "test-only-board",
        "generated_at_utc": generated.isoformat(),
        "game_count": games,
        "games": entries,
    }
    path = data_dir / "predictions" / "latest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(board), encoding="utf-8")


def _thresholds() -> ReadinessThresholds:
    return ReadinessThresholds(
        min_games_covered_today=1,
        min_full_15_groups_today=0,
        max_observation_age_hours=8,
        max_prediction_age_hours=24,
        min_rows_per_required_target=1,
        min_distinct_games_per_required_target=1,
    )


def test_strict_readiness_requires_every_target_on_a_fresh_stats_board(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_board(tmp_path, now)

    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())

    assert report.ready is True
    assert report.blockers == ()
    assert len(report.evidence["predictions"]["required_targets"]) == 15
    assert set(report.evidence["predictions"]["target_counts"]) == set(
        DEFAULT_REQUIRED_PREDICTION_TARGETS
    )
    assert report.evidence["board"]["run_id"] == "test-only-board"
    # over_1q still fails revalidation (2026-11-19). 1Q is an optional segment, so the
    # unvalidated target is excluded (research only) and does not block FG/1H.
    evidence = report.evidence["predictions"]
    assert evidence["excluded_unvalidated_optional_targets"] == ["over_1q"]
    assert evidence["stub_required_targets"] == []


def test_strict_readiness_blocks_core_targets_the_board_did_not_project(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_board(tmp_path, now, drop_segment="1H")
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert report.ready is False
    assert any(
        "required target row counts" in item and "home_cover_1h" in item for item in report.blockers
    )


def test_optional_1q_coverage_never_holds_up_fg_and_1h(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_board(tmp_path, now, drop_segment="1Q")
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert report.ready is True, report.blockers
    short = report.evidence["predictions"]["short_coverage_optional_targets"]
    assert "away_team_total_1q" in short and "home_cover_1q" in short


def test_hosted_coverage_thresholds_are_capped_at_the_board_games(tmp_path: Path) -> None:
    # Production thresholds (100 rows / 100 games) were sized for Stack B artifacts; a
    # board holds only upcoming games, so coverage means every servable board game.
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    hosted = replace(
        _thresholds(), min_rows_per_required_target=100, min_distinct_games_per_required_target=100
    )
    _write_board(tmp_path, now, games=3)
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=hosted)
    assert report.ready is True, report.blockers
    evidence = report.evidence["predictions"]
    assert evidence["servable_board_games"] == 3
    assert evidence["min_distinct_games_per_required_target"] == 3
    assert evidence["configured_min_distinct_games_per_required_target"] == 100
    # One game without 1H scores: the 1H targets no longer cover every board game.
    _write_board(tmp_path, now, games=3, drop_segment="1H", drop_segment_games=1)
    partial = evaluate_readiness(tmp_path, now_utc=now, thresholds=hosted)
    assert partial.ready is False
    assert any("game coverage" in item and "home_cover_1h" in item for item in partial.blockers)


def test_strict_readiness_blocks_stale_future_missing_or_non_stats_board(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))

    _write_board(tmp_path, now - timedelta(hours=25))
    stale = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert stale.ready is False
    assert "published board is older than 24 hours" in stale.blockers

    _write_board(tmp_path, now + timedelta(minutes=1))
    future = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert "published board generated_at_utc is in the future" in future.blockers

    _write_board(tmp_path, now, primary_output="ridgecv_market_anchor_v2", game_model="ridgecv_x")
    market = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert market.ready is False
    assert any("not a stats model" in item for item in market.blockers)
    assert any("required target row counts" in item for item in market.blockers)

    (tmp_path / "predictions" / "latest.json").unlink()
    missing = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert "published prediction board is unavailable" in missing.blockers
    assert missing.evidence["board"]["available"] is False


def test_strict_readiness_does_not_read_retained_stack_b_artifacts(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_board(tmp_path, now)
    stale_dir = tmp_path / "pipeline" / "2026-01-01"
    stale_dir.mkdir(parents=True)
    (stale_dir / "predictions.json").write_text("{TEST_ONLY malformed", encoding="utf-8")
    (stale_dir / "pipeline_run.json").write_text(
        json.dumps(
            {
                "season": 2025,
                "run_completed_utc": "2026-01-01T00:00:00+00:00",
                "source_gaps": [{"source": "x"}],
            }
        ),
        encoding="utf-8",
    )
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert report.ready is True and report.blockers == ()


def test_strict_readiness_reports_malformed_or_unreadable_boards(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    path = tmp_path / "predictions" / "latest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "primary_output": STATS_MODEL,
                "generated_at_utc": now.isoformat(),
                "games": [None, "x", {"game": 3}],
            }
        ),
        encoding="utf-8",
    )
    malformed = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert malformed.ready is False
    assert any("required target row counts" in item for item in malformed.blockers)

    path.write_text("{TEST_ONLY truncated", encoding="utf-8")
    unreadable = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert "published prediction board is unavailable" in unreadable.blockers
    assert "unreadable" in unreadable.evidence["board"]["load_error"]


def test_strict_readiness_skips_uncertified_board_projections(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_board(tmp_path, now)
    path = tmp_path / "predictions" / "latest.json"
    board = json.loads(path.read_text(encoding="utf-8"))
    del board["games"][0]["preview"]["market_inputs_used"]
    path.write_text(json.dumps(board), encoding="utf-8")
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert report.ready is False
    assert report.evidence["predictions"]["latest_count"] == 0


def test_coverage_counts_only_servable_games(tmp_path: Path) -> None:
    # A game with 1H scores but no FG projection is not servable: its 1H rows must not
    # stand in for a servable game that lacks 1H.
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    hosted = replace(
        _thresholds(), min_rows_per_required_target=100, min_distinct_games_per_required_target=100
    )
    _write_board(tmp_path, now, games=3, drop_segment="1H", drop_segment_games=1)
    path = tmp_path / "predictions" / "latest.json"
    board = json.loads(path.read_text(encoding="utf-8"))
    extra = json.loads(json.dumps(board["games"][1]))
    extra["game"]["game_id"] = "g-no-fg"
    extra["preview"]["predicted_home_score"] = None
    extra["preview"]["predicted_away_score"] = None
    board["games"].append(extra)
    path.write_text(json.dumps(board), encoding="utf-8")
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=hosted)
    assert report.evidence["predictions"]["servable_board_games"] == 3
    assert report.ready is False
    assert any("game coverage" in item and "home_cover_1h" in item for item in report.blockers)
