"""The card never serves market-anchor identity, market-blended ML, or unsourced 1Q rows."""

from __future__ import annotations

import math
from typing import Any

from gbsv_nfl.evaluation.stats_card_source import (
    STATS_QUALITY,
    has_stats_source,
    overlay_stats_predictions,
    stats_projection,
)
from gbsv_nfl.models.stats_ensemble import market_inputs_used

PREVIEW: dict[str, Any] = {
    "model_id": "stats_ensemble_v5_joint",
    "predicted_home_score": 28.0,
    "predicted_away_score": 21.0,
    "home_win_prob": 0.99,  # deliberately inconsistent: only stats-only board probs are used
    "market_inputs_used": False,
    "segments": {
        "1H": {
            "model_id": "stats_segment_mc_v1",
            "predicted_home_score": 14.0,
            "predicted_away_score": 10.5,
        },
        "1Q": {"model_id": None, "predicted_home_score": None, "predicted_away_score": None},
    },
}
BOARD = {"games": [{"game": {"game_id": "g1"}, "preview": PREVIEW}]}


def test_all_artifact_quality_labels_are_isolated_from_stats_validation() -> None:
    artifact: dict[str, Any] = {
        "g1": {
            "home_cover": {
                "model_kind": "regression",
                "line_used": -7.5,
                "model_quality": "candidate_v2_ridgecv_market_anchor",
            },
            "home_win": {"model_kind": "classification", "model_quality": "walk_forward_x"},
        }
    }
    card = overlay_stats_predictions(artifact, BOARD, ["g1"])["g1"]
    # home_cover passed the 2026-10-23 revalidation: validated accuracy, never promotable.
    assert card["home_cover"]["model_quality"] == "stats_derived_validated_v1"
    assert STATS_QUALITY.endswith("_stub")
    assert card["home_cover"]["artifact_model_quality"] == "candidate_v2_ridgecv_market_anchor"
    assert card["home_cover"]["market_inputs_used"] is False
    # home_win passed the stats-derivation backtest: validated accuracy, never promotable.
    assert card["home_win"]["model_quality"] == "stats_derived_validated_v1"
    assert card["home_win"]["projection_validation_status"] == (
        "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"
    )
    assert card["home_win"]["artifact_model_quality"] == "walk_forward_x"
    assert card["home_cover"]["projection_validation_status"] == (
        "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"
    )
    assert not card["home_cover"]["model_quality"].endswith("_stub")
    for row in card.values():
        assert row["model_quality"] != "walk_forward_x"
        assert row["model_quality_blockers"]


def test_1q_spread_unavailable_without_stats_source() -> None:
    assert not has_stats_source(PREVIEW, "1Q")
    assert has_stats_source(PREVIEW, "1H")
    artifact: dict[str, Any] = {
        "g1": {"home_cover_1q": {"model_kind": "regression", "line_used": -3.0}}
    }
    assert "home_cover_1q" not in overlay_stats_predictions(artifact, BOARD, ["g1"])["g1"]


def test_finite_scores_from_a_non_stats_model_cannot_supply_card_projection() -> None:
    preview = {**PREVIEW, "model_id": "ridgecv_market_anchor_v2_pit"}
    assert not has_stats_source(preview, "FG")
    board = {"games": [{"game": {"game_id": "g1"}, "preview": preview}]}
    artifact = {"g1": {"home_cover": {"model_kind": "regression"}}}
    assert overlay_stats_predictions(artifact, board, ["g1"]) == {"g1": {}}


def test_fg_ml_is_the_board_calibrated_prob_when_stats_only() -> None:
    ml = stats_projection(PREVIEW, "FG", "moneyline")
    assert ml is not None
    assert ml["p_calibrated"] == 0.99  # identical to the board (one FG number per game)


def test_ml_falls_back_to_predicted_score_when_board_used_market_inputs() -> None:
    preview = {**PREVIEW, "market_inputs_used": True}
    ml = stats_projection(preview, "FG", "moneyline")
    assert ml is not None
    assert ml["p_calibrated"] < 0.9  # market-informed board prob must not leak
    sp = stats_projection(preview, "FG", "spread")
    assert sp is not None
    expected = 0.5 * (1 + math.erf(sp["mu"] / (sp["sigma"] * math.sqrt(2))))
    assert math.isclose(ml["p_calibrated"], expected, abs_tol=1e-5)


def test_market_inputs_used_is_computed_from_inputs() -> None:
    assert market_inputs_used({"epa_d": 0.1, "elo": 3.0}) is False
    assert market_inputs_used({"epa_d": 0.1, "market_spread": -3.0}) is True
    assert market_inputs_used({"total_line_close": 44.5}) is True
