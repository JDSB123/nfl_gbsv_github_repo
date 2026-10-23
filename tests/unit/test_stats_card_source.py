"""The pick card projects from the board's stats-only predicted score (one source)."""

from __future__ import annotations

import math

from gbsv_nfl.evaluation.stats_card_source import (
    STATS_FAMILY,
    STATS_UNVALIDATED_QUALITY,
    overlay_stats_predictions,
    stats_projection,
)

PREVIEW = {
    "model_id": "stats_ensemble_v5_joint",
    "predicted_home_score": 27.3,
    "predicted_away_score": 23.6,
    "home_win_prob": 0.624,
    "segments": {
        "1H": {"predicted_home_score": 14.32, "predicted_away_score": 11.48},
        "1Q": {"predicted_home_score": 5.6, "predicted_away_score": 4.4, "home_win_prob": 0.55},
    },
}
BOARD = {"games": [{"game": {"game_id": "g1"}, "preview": PREVIEW}]}


def _artifact(kind: str, family: str = "ridgecv_market_anchor_v2_pit") -> dict[str, object]:
    return {
        "model_kind": kind,
        "mu": -0.53,
        "sigma": 13.0,
        "p_calibrated": 0.506,
        "line_used": 1.6,
        "model_feature_family": family,
        "model_quality": "walk_forward_logistic_stub",
        "model_variant": "independent:curated_ridge",
    }


def test_fg_cells_follow_board_score() -> None:
    sp = stats_projection(PREVIEW, "FG", "spread")
    tot = stats_projection(PREVIEW, "FG", "total")
    home = stats_projection(PREVIEW, "FG", "home_team_total")
    away = stats_projection(PREVIEW, "FG", "away_team_total")
    assert sp and tot and home and away
    assert math.isclose(sp["mu"], 3.7, abs_tol=1e-6)
    assert math.isclose(tot["mu"], 50.9, abs_tol=1e-6)
    assert math.isclose(home["mu"] + away["mu"], tot["mu"], abs_tol=1e-6)
    assert math.isclose(home["mu"] - away["mu"], sp["mu"], abs_tol=1e-6)
    assert sp["sigma"] > 0 and tot["sigma"] > 0


def test_moneyline_derives_from_predicted_score_and_has_no_line() -> None:
    ml = stats_projection(PREVIEW, "FG", "moneyline")
    assert ml is not None
    assert ml["model_kind"] == "classification" and ml["mu"] is None and ml["sigma"] is None
    # FG: identical to the board's stats-only calibrated win probability
    assert ml["probability_method"] == "board_calibrated_home_win_prob"
    assert ml["p_calibrated"] == PREVIEW["home_win_prob"]
    h1 = stats_projection(PREVIEW, "1H", "moneyline")
    assert h1 and 0.5 < h1["p_calibrated"] < 1.0  # home leads 1H -> > 0.5


def test_overlay_replaces_market_family_and_separates_validation_metadata() -> None:
    artifact = {
        "g1": {"home_cover": _artifact("regression"), "home_win": _artifact("classification")},
        "g2": {"home_cover": _artifact("regression")},
    }
    out = overlay_stats_predictions(artifact, BOARD, ["g1", "g2"])
    cover = out["g1"]["home_cover"]
    assert cover["model_feature_family"] == STATS_FAMILY
    assert cover["artifact_feature_family"] == "ridgecv_market_anchor_v2_pit"
    assert math.isclose(cover["mu"], 3.7, abs_tol=1e-6)  # was -0.53 (opposite direction)
    # FG spread passed the 2026-10-23 revalidation (accuracy only, never a lean).
    assert cover["model_quality"] == "stats_derived_validated_v1"
    assert STATS_UNVALIDATED_QUALITY.endswith("_stub")
    assert cover["artifact_model_quality"] == "walk_forward_logistic_stub"
    assert cover["projection_validation_status"] == "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"
    assert out["g1"]["home_win"]["line_used"] is None
    # No board projection -> no market-family fallback.
    assert out["g2"] == {}


def test_market_artifact_promotion_cannot_validate_the_stats_projection() -> None:
    from gbsv_nfl.evaluation.picks import _model_projection, _public_model_diagnostic
    from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
    from gbsv_nfl.models.quality import CLV_CANDIDATE_QUALITY

    candidate = _artifact("classification")
    candidate.update(
        {
            "target": "home_win",
            "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
            "model_quality": CLV_CANDIDATE_QUALITY,
        }
    )
    stats = overlay_stats_predictions({"g1": {"home_win": candidate}}, BOARD, ["g1"])
    model = _public_model_diagnostic(stats["g1"]["home_win"], {"metrics": {"clv": 0.04}})
    # The stats derivation's own backtest label, never the market artifact's CLV label.
    assert model["quality"] == "stats_derived_validated_v1"
    assert model["quality"] != CLV_CANDIDATE_QUALITY
    assert model["artifact_model_quality"] == CLV_CANDIDATE_QUALITY
    assert model["quality_metrics"] == {}
    assert model["artifact_quality_metrics"] == {"clv": 0.04}
    projection = _model_projection(
        {
            "games": [
                {
                    "cells": [
                        {
                            "segment": "FG",
                            "market": "moneyline",
                            "model": model,
                        }
                    ]
                }
            ]
        }
    )
    assert projection["validated_actionable_count"] == 0
