import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.readiness import (
    ReadinessThresholds,
    evaluate_readiness,
    parse_required_targets_csv,
)
from gbsv_nfl.storage.observations import ObservationStore


def _obs(observation_id: str, game_id: str, ts: datetime) -> OddsObservation:
    return OddsObservation(
        observation_id=observation_id,
        game_id=game_id,
        provider="the_odds_api",
        provider_event_id=f"event-{game_id}",
        bookmaker="book-1",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        side="Seattle Seahawks",
        line=None,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=0.5235602094,
        provider_timestamp_utc=ts,
        ingested_at_utc=ts,
        is_live=False,
        raw_payload_ref="raw/ref",
    )


def test_readiness_blocks_when_model_is_stub(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now),))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps([{"game_id": "g1", "model_quality": "walk_forward_logistic_stub", "clv": None}]),
        encoding="utf-8",
    )

    report = evaluate_readiness(data_dir, now_utc=now)
    assert report.ready is False
    assert any("stub" in blocker for blocker in report.blockers)


def test_readiness_can_be_ready_with_relaxed_thresholds_and_non_stub(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [{"game_id": "g1", "target": "home_win", "model_quality": "candidate_v1", "clv": 0.01}]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=24,
            required_prediction_targets=("home_win",),
        ),
    )
    assert report.ready is True
    assert report.blockers == ()


def test_readiness_stub_gate_applies_only_to_required_targets(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"game_id": "g1", "target": "home_win", "model_quality": "candidate_v1", "clv": 0.01},
        # experimental, non-required target that has not earned promotion
        {
            "game_id": "g1",
            "target": "over_1q",
            "model_quality": "walk_forward_ridge_stub",
            "clv": None,
        },
    ]
    pipeline_dir.joinpath("predictions.json").write_text(json.dumps(rows), encoding="utf-8")
    thresholds = ReadinessThresholds(
        min_games_covered_today=1,
        min_full_15_groups_today=0,
        max_observation_age_hours=24,
        required_prediction_targets=("home_win",),
    )

    report = evaluate_readiness(data_dir, now_utc=now, thresholds=thresholds)
    assert report.ready is True
    assert report.evidence["predictions"]["stub_targets"] == ["over_1q"]
    assert report.evidence["predictions"]["stub_required_targets"] == []

    # The same stub target blocks as soon as it is required.
    required = ReadinessThresholds(
        min_games_covered_today=1,
        min_full_15_groups_today=0,
        max_observation_age_hours=24,
        required_prediction_targets=("home_win", "over_1q"),
    )
    blocked = evaluate_readiness(data_dir, now_utc=now, thresholds=required)
    assert blocked.ready is False
    assert "model quality is still stub for required targets: over_1q" in blocked.blockers


def test_readiness_serving_window_spans_utc_midnight_without_date_guessing(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    quote_ts = datetime(2026, 9, 9, 23, 30, tzinfo=UTC)
    now = datetime(2026, 9, 10, 0, 30, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", quote_ts), _obs("o2", "g2", quote_ts)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [{"game_id": "g1", "target": "home_win", "model_quality": "candidate_v1", "clv": 0.01}]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=2,
            required_prediction_targets=("home_win",),
        ),
    )

    assert report.ready is True
    assert report.quote_date_utc == "2026-09-10"
    assert "quote_date_selection" not in report.evidence
    assert report.evidence["serving_window"] == {
        "start_utc": "2026-09-09T22:30:00+00:00",
        "end_utc": "2026-09-10T00:30:00+00:00",
        "max_observation_age_hours": 2,
        "observation_count": 2,
    }


def test_readiness_blocks_when_only_observations_are_outside_serving_window(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    stale_ts = datetime(2026, 9, 8, 12, 0, tzinfo=UTC)
    now = datetime(2026, 9, 10, 0, 30, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", stale_ts), _obs("o2", "g2", stale_ts)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [{"game_id": "g1", "target": "home_win", "model_quality": "candidate_v1", "clv": 0.01}]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=8,
            required_prediction_targets=("home_win",),
        ),
    )

    assert report.ready is False
    assert any(
        blocker.startswith("no observations within serving window") for blocker in report.blockers
    )
    assert report.evidence["serving_window"]["observation_count"] == 0


def test_readiness_reports_prediction_artifact_errors_explicitly(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now),))

    report = evaluate_readiness(data_dir, now_utc=now)
    assert any("pipeline artifact root missing" in blocker for blocker in report.blockers)

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate_readiness(data_dir, now_utc=now)
    assert any("predictions artifact missing" in blocker for blocker in report.blockers)

    pipeline_dir.joinpath("predictions.json").write_text("{not json", encoding="utf-8")
    report = evaluate_readiness(data_dir, now_utc=now)
    assert any("not valid JSON" in blocker for blocker in report.blockers)

    pipeline_dir.joinpath("predictions.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
    report = evaluate_readiness(data_dir, now_utc=now)
    assert any("not a JSON list" in blocker for blocker in report.blockers)

    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps([{"game_id": "g1", "target": "home_win", "clv": 0.01}, 5]),
        encoding="utf-8",
    )
    report = evaluate_readiness(data_dir, now_utc=now)
    assert any("1 non-object rows" in blocker for blocker in report.blockers)
    assert any("1 rows without model_quality" in blocker for blocker in report.blockers)
    assert report.evidence["predictions"]["artifact_errors"] == [
        "predictions artifact has 1 non-object rows"
    ]


def test_parse_required_targets_csv_rejects_empty_and_unknown_values() -> None:
    assert parse_required_targets_csv(None, default=("home_win",)) == ("home_win",)
    assert parse_required_targets_csv("home_win, over_1h,home_win", default=()) == (
        "home_win",
        "over_1h",
    )
    with pytest.raises(ValueError, match="contains no targets"):
        parse_required_targets_csv(" , ", default=("home_win",))
    with pytest.raises(ValueError, match="unknown targets"):
        parse_required_targets_csv("home_win,mystery", default=("home_win",))


def test_readiness_blocks_on_unknown_prediction_target(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [
                {
                    "game_id": "g1",
                    "target": "mystery_target",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                }
            ]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=24,
        ),
    )
    assert report.ready is False
    assert any("unknown target labels" in blocker for blocker in report.blockers)


def test_readiness_blocks_on_duplicate_game_target_rows(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [
                {
                    "game_id": "g1",
                    "target": "home_win",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                },
                {
                    "game_id": "g1",
                    "target": "home_win",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                },
            ]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=24,
        ),
    )
    assert report.ready is False
    assert any("duplicate game/target rows" in blocker for blocker in report.blockers)


def test_readiness_blocks_when_required_target_row_depth_is_too_low(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [
                {
                    "game_id": "g1",
                    "target": "home_win",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                }
            ]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=24,
            required_prediction_targets=("home_win",),
            min_rows_per_required_target=2,
            min_distinct_games_per_required_target=1,
        ),
    )
    assert report.ready is False
    assert any("required target row counts" in blocker for blocker in report.blockers)


def test_readiness_blocks_when_required_target_game_coverage_is_too_low(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [
                {
                    "game_id": "g1",
                    "target": "home_win",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                },
                {
                    "game_id": "g2",
                    "target": "home_cover",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                },
            ]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=24,
            required_prediction_targets=("home_win",),
            min_rows_per_required_target=1,
            min_distinct_games_per_required_target=2,
        ),
    )
    assert report.ready is False
    assert any("required target game coverage" in blocker for blocker in report.blockers)


def test_readiness_blocks_when_required_1h_target_row_depth_is_too_low(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [
                {
                    "game_id": "g1",
                    "target": "home_win_1h",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                }
            ]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=24,
            required_prediction_targets=(),
            required_fg_targets=(),
            required_1h_targets=("home_win_1h",),
            required_1q_targets=(),
            min_rows_per_required_target=2,
            min_distinct_games_per_required_target=1,
        ),
    )
    assert report.ready is False
    assert any("missing 1H target row counts" in blocker for blocker in report.blockers)


def test_readiness_global_required_targets_override_segment_defaults(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", now), _obs("o2", "g2", now)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps(
            [
                {
                    "game_id": "g1",
                    "target": "home_win",
                    "model_quality": "candidate_v1",
                    "clv": 0.01,
                }
            ]
        ),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=24,
            required_prediction_targets=("home_win",),
        ),
    )
    assert report.ready is True
