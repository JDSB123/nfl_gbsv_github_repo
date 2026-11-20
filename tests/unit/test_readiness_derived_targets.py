"""Validated stats-derived targets are not reported as stub staking blockers."""

from __future__ import annotations

from gbsv_nfl.evaluation.readiness_strict import ReadinessThresholds, _validate_predictions


def _rows(quality: str) -> list[dict[str, object]]:
    targets = ("home_win", "home_win_1h", "home_win_1q", "away_team_total_1q", "over_1q")
    return [
        {"game_id": f"g{i}", "target": t, "model_quality": quality}
        for i in range(3)
        for t in targets
    ]


def test_stub_blocker_lists_only_targets_still_served_as_stub() -> None:
    thresholds = ReadinessThresholds(
        required_prediction_targets=(
            "home_win",
            "home_win_1h",
            "home_win_1q",
            "away_team_total_1q",
            "over_1q",
        ),
        # Isolate the derived-target exemption from the optional-segment exclusion.
        optional_target_segments=frozenset(),
    )
    _, blockers = _validate_predictions(_rows("stats_identity_revalidation_stub"), thresholds)
    stub = [b for b in blockers if "still stub" in b]
    assert stub == ["model quality is still stub for required targets: over_1q"]
