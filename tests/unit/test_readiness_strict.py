import json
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
) -> None:
    """A minimal TEST_ONLY published board: one game, FG + 1H + 1Q stats scores."""
    segments = {
        seg: {
            "model_id": "stats_segment_test_only",
            "predicted_home_score": None if seg == drop_segment else home,
            "predicted_away_score": None if seg == drop_segment else away,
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
    board = {
        "primary_output": primary_output,
        "run_id": "test-only-board",
        "generated_at_utc": generated.isoformat(),
        "game_count": 1,
        "games": [{"game": {"game_id": "g1"}, "preview": preview}],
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


def test_strict_readiness_blocks_targets_the_board_did_not_project(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_board(tmp_path, now, drop_segment="1Q")
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert report.ready is False
    assert any(
        "required target row counts" in item and "away_team_total_1q" in item
        for item in report.blockers
    )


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
