"""Unvalidated optional (1Q) targets are research only and do not block core markets.

docs/audits/OPTIONAL_UNVALIDATED_TARGETS_2026-11-20.md
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from test_picks import NOW, _cell, _prediction, _record, _two_sided, _write_artifacts

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.evaluation import readiness_strict
from gbsv_nfl.evaluation.picks import build_today_pick_card
from gbsv_nfl.evaluation.readiness_strict import (
    OPTIONAL_TARGET_SEGMENTS,
    TARGET_SEGMENT,
    ReadinessThresholds,
    _validate_predictions,
)
from gbsv_nfl.evaluation.stats_card_source import (
    STATS_DERIVED_TARGETS,
    stats_projection_gate,
)
from gbsv_nfl.storage.observations import ObservationStore

STUB = "stats_identity_revalidation_stub"


def _rows(stub_targets: set[str]) -> list[dict[str, object]]:
    return [
        {
            "game_id": f"g{i}",
            "target": target,
            "model_quality": STUB if target in stub_targets else "candidate_test_only",
        }
        for i in range(2)
        for target in readiness_strict.DEFAULT_REQUIRED_PREDICTION_TARGETS
    ]


def test_only_1q_is_optional() -> None:
    assert frozenset({"1Q"}) == OPTIONAL_TARGET_SEGMENTS
    assert TARGET_SEGMENT["over_1q"] == "1Q"


def test_unvalidated_optional_target_is_excluded_not_blocking() -> None:
    evidence, blockers = _validate_predictions(_rows({"over_1q"}), ReadinessThresholds())
    assert not any("stub" in b for b in blockers)
    assert evidence["excluded_unvalidated_optional_targets"] == ["over_1q"]
    assert evidence["stub_required_targets"] == []
    # Still served and still required for row coverage.
    assert "over_1q" in evidence["required_targets"]


def test_unvalidated_core_target_still_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate a core FG/1H target losing its validation.
    monkeypatch.setattr(readiness_strict, "STATS_DERIVED_TARGETS", frozenset())
    evidence, blockers = _validate_predictions(
        _rows({"over_1q", "home_cover", "over_1h"}), ReadinessThresholds()
    )
    assert "model quality is still stub for required targets: home_cover, over_1h" in blockers
    assert evidence["excluded_unvalidated_optional_targets"] == ["over_1q"]


def test_rule_is_by_segment_not_by_target() -> None:
    q1 = [t for t, s in TARGET_SEGMENT.items() if s == "1Q"]
    evidence, blockers = _validate_predictions(_rows(set(q1)), ReadinessThresholds())
    excluded = set(evidence["excluded_unvalidated_optional_targets"])
    # Validated stats-derived 1Q targets are not stubs; every remaining 1Q stub is excluded.
    assert excluded == set(q1) - STATS_DERIVED_TARGETS
    assert not any("stub" in b for b in blockers)


def test_disabling_optional_tier_restores_blocker() -> None:
    _, blockers = _validate_predictions(
        _rows({"over_1q"}), ReadinessThresholds(optional_target_segments=frozenset())
    )
    assert "model quality is still stub for required targets: over_1q" in blockers


def test_unvalidated_over_1q_is_served_as_stub_quality() -> None:
    assert "over_1q" not in STATS_DERIVED_TARGETS
    gate = stats_projection_gate("over_1q", qb_blocked=False, weather_blocked=False)
    assert gate["model_quality"].endswith("_stub")
    assert gate["projection_validation_status"] == "REQUIRES_REVALIDATION"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_unvalidated_over_1q_never_leans_or_stakes(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(
        tmp_path,
        [
            _prediction(
                "over_1q",
                0.75,
                model_quality=STUB,
                projection_validation_status=("REQUIRES_REVALIDATION"),
            )
        ],
    )
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FIRST_QUARTER, market=Market.TOTAL, p_home=0.5, line=9.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(
        tmp_path, season=2026, now_utc=NOW, lookahead_hours=24, unlock_staking=True
    )

    row = _cell(result.payload, "1Q", "total")
    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert result.payload["staking_policy"] == "PASS"
    assert result.payload["official_bet_count"] == 0
    assert result.payload["tracking_lean_count"] == 0
