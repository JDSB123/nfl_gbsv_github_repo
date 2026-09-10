import json
from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.readiness import ReadinessThresholds, evaluate_readiness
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
        json.dumps([{"game_id": "g1", "model_quality": "candidate_v1", "clv": 0.01}]),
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
    assert report.ready is True
    assert report.blockers == ()


def test_readiness_uses_latest_quote_date_across_utc_midnight(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    quote_ts = datetime(2026, 9, 9, 23, 30, tzinfo=UTC)
    now = datetime(2026, 9, 10, 0, 30, tzinfo=UTC)
    ObservationStore(data_dir).persist((_obs("o1", "g1", quote_ts), _obs("o2", "g2", quote_ts)))

    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    pipeline_dir.joinpath("predictions.json").write_text(
        json.dumps([{"game_id": "g1", "model_quality": "candidate_v1", "clv": 0.01}]),
        encoding="utf-8",
    )

    report = evaluate_readiness(
        data_dir,
        now_utc=now,
        thresholds=ReadinessThresholds(
            min_games_covered_today=1,
            min_full_15_groups_today=0,
            max_observation_age_hours=2,
        ),
    )

    assert report.ready is True
    assert report.quote_date_utc == "2026-09-09"
    assert report.evidence["quote_date_selection"] == {
        "current_utc_date": "2026-09-10",
        "selected_quote_date": "2026-09-09",
    }
