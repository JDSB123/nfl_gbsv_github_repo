"""Forward-CLV OR-path gate (ADR_CLV_BENCHMARK_METHODOLOGY Option B) must not be gameable."""

from __future__ import annotations

import random
from typing import Any

from gbsv_nfl.cli import _apply_clv_gate
from gbsv_nfl.models.quality import (
    CLV_CANDIDATE_QUALITY,
    CLV_GATE_MIN_GAMES,
    bca_lower_bound,
    clv_gate_metrics,
    promote_clv_quality,
)


def _noise(n: int, mean: float, sd: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(mean, sd) for _ in range(n)]


def test_small_sample_fails_even_with_strong_positive_mean() -> None:
    values = [0.02] * (CLV_GATE_MIN_GAMES - 1)
    label, gate = promote_clv_quality(values)
    assert label is None
    assert gate["passed"] is False
    assert any("insufficient forward CLV games" in b for b in gate["blockers"])


def test_positive_point_estimate_with_nonpositive_lower_bound_fails() -> None:
    # Mean ~ +0.0005 with sd 0.04 at N=264 (the real FG moneyline profile) cannot clear.
    values = _noise(264, 0.0005, 0.04, seed=1)
    label, gate = promote_clv_quality(values)
    assert label is None
    assert gate["games_scored"] == 264
    assert gate["lower_95_bca"] is not None and gate["lower_95_bca"] <= 0.0
    assert any("lower-95" in b for b in gate["blockers"])


def test_positive_mean_driven_by_outliers_fails_direction_check() -> None:
    # Majority small losses, few huge wins: mean and lower bound can be > 0 but beat rate < .5.
    values = [-0.001] * 180 + [0.05] * 40
    label, gate = promote_clv_quality(values)
    assert gate["beat_close_rate"] is not None and gate["beat_close_rate"] < 0.5
    assert label is None
    assert any("beat-close rate" in b for b in gate["blockers"])


def test_genuine_edge_passes_all_three_conditions() -> None:
    values = _noise(400, 0.012, 0.03, seed=7)
    label, gate = promote_clv_quality(values)
    assert label == CLV_CANDIDATE_QUALITY
    assert gate["passed"] is True
    assert gate["blockers"] == []


def test_bca_lower_bound_is_below_mean_and_deterministic() -> None:
    values = _noise(300, 0.01, 0.03, seed=3)
    a = bca_lower_bound(values)
    b = bca_lower_bound(values)
    assert a == b
    assert a < sum(values) / len(values)


def test_apply_clv_gate_only_upgrades_failed_targets_and_records_audit_block() -> None:
    passing_preds = [{"target": "home_cover", "clv": v} for v in _noise(400, 0.012, 0.03, 11)]
    stub_pass_preds = [{"target": "home_win", "clv": v} for v in _noise(400, 0.012, 0.03, 12)]
    stub_fail_preds = [{"target": "over_1q", "clv": v} for v in _noise(400, -0.002, 0.03, 13)]
    predictions = passing_preds + stub_pass_preds + stub_fail_preds
    quality: dict[str, dict[str, Any]] = {
        "home_cover": {
            "model_quality": "candidate_v2_ridgecv_market_anchor",
            "quality_blockers": [],
        },
        "home_win": {"model_quality": "walk_forward_logistic_stub", "quality_blockers": ["x"]},
        "over_1q": {"model_quality": "walk_forward_ridgecv_stub", "quality_blockers": ["y"]},
    }
    _apply_clv_gate(predictions, quality)

    # Closing-line pass is never altered even though its CLV would pass.
    assert quality["home_cover"]["model_quality"] == "candidate_v2_ridgecv_market_anchor"
    assert quality["home_cover"]["clv_gate"]["applied"] is False
    # Stub with genuine forward CLV is upgraded with audit trail.
    assert quality["home_win"]["model_quality"] == CLV_CANDIDATE_QUALITY
    assert quality["home_win"]["closing_line_blockers"] == ["x"]
    assert quality["home_win"]["clv_gate"]["applied"] is True
    assert all(p["promoted_via"] == "forward_clv_gate" for p in stub_pass_preds)
    # Stub without edge stays a stub.
    assert quality["over_1q"]["model_quality"] == "walk_forward_ridgecv_stub"
    assert quality["over_1q"]["quality_blockers"] == ["y"]
    assert "clv_gate" in quality["over_1q"]


def test_metrics_block_has_pre_registered_constants() -> None:
    gate = clv_gate_metrics([])
    assert gate["min_games"] == 200
    assert gate["min_beat_close_rate"] == 0.50
