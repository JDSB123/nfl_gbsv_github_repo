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


def _write_bundle(
    data_dir: Path,
    now: datetime,
    *,
    stub_target: str | None = None,
    omit_target: str | None = None,
    source_gaps: list[dict[str, str]] | None = None,
) -> None:
    directory = data_dir / "pipeline" / now.date().isoformat()
    directory.mkdir(parents=True, exist_ok=True)
    predictions = []
    quality = {}
    for target in DEFAULT_REQUIRED_PREDICTION_TARGETS:
        if target == omit_target:
            continue
        model_quality = (
            "walk_forward_ridgecv_stub" if target == stub_target else "candidate_test_only"
        )
        predictions.append(
            {
                "game_id": "g1",
                "target": target,
                "model_quality": model_quality,
                "clv": 0.01 if target == "home_win" else None,
            }
        )
        quality[target] = {
            "model_quality": model_quality,
            "quality_blockers": [],
        }
    (directory / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    (directory / "model_quality.json").write_text(
        json.dumps({"target_quality": quality}), encoding="utf-8"
    )
    (directory / "pipeline_run.json").write_text(
        json.dumps(
            {
                "season": 2026,
                "run_completed_utc": now.isoformat(),
                "ingestion_errors": [],
                "source_gaps": source_gaps or [],
            }
        ),
        encoding="utf-8",
    )


def _thresholds() -> ReadinessThresholds:
    return ReadinessThresholds(
        min_games_covered_today=1,
        min_full_15_groups_today=0,
        max_observation_age_hours=8,
        max_prediction_age_hours=24,
        min_rows_per_required_target=1,
        min_distinct_games_per_required_target=1,
    )


def test_strict_readiness_requires_all_fifteen_promoted_targets(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_bundle(tmp_path, now)

    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())

    assert report.ready is True
    assert report.blockers == ()
    assert len(report.evidence["predictions"]["required_targets"]) == 15
    assert set(report.evidence["predictions"]["target_counts"]) == set(
        DEFAULT_REQUIRED_PREDICTION_TARGETS
    )


def test_strict_readiness_blocks_missing_or_stub_team_total(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write_bundle(tmp_path, now, omit_target="away_team_total_1q")
    missing = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert missing.ready is False
    assert any("required target row counts" in item for item in missing.blockers)

    # over_1q still fails revalidation (2026-11-19). 1Q is an optional segment, so the
    # unvalidated target is excluded (research only) and does not block FG/1H.
    _write_bundle(tmp_path, now, stub_target="over_1q")
    optional = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert optional.ready is True
    assert not any("stub" in item for item in optional.blockers)
    evidence = optional.evidence["predictions"]
    assert evidence["excluded_unvalidated_optional_targets"] == ["over_1q"]
    assert evidence["stub_required_targets"] == []


def test_strict_readiness_blocks_stale_manifest_and_source_gaps(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    old = now - timedelta(hours=25)
    _write_bundle(
        tmp_path,
        old,
        source_gaps=[{"source": "nflverse_injuries", "error": "unavailable"}],
    )

    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())

    assert report.ready is False
    assert any("older than 24 hours" in item for item in report.blockers)
    assert any("source gaps" in item for item in report.blockers)
