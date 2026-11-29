"""Public board projection contract: coherent scores/margin/spread; Normal-only fire."""

from __future__ import annotations

from typing import Any

import pytest

from gbsv_nfl.pipeline.board_preview import build_game_preview
from gbsv_nfl.pipeline.board_pricing import fire
from gbsv_nfl.pipeline.board_projection import (
    PUBLIC_SCORE_PRECISION,
    public_projection,
    publish_public_projection,
)


def test_public_projection_scores_margin_spread_consistent() -> None:
    # Drift case: MC means disagree with analytic margin/total.
    ens = {"home_points": 27.4, "away_points": 20.1, "home_margin": 7.15, "total": 47.3}
    proj = public_projection(ens)
    assert proj is not None
    h, a, m, t, sp = (
        proj["home_points"],
        proj["away_points"],
        proj["home_margin"],
        proj["total"],
        proj["home_spread"],
    )
    assert round(h + a, PUBLIC_SCORE_PRECISION) == t
    assert round(h - a, PUBLIC_SCORE_PRECISION) == m
    assert sp == pytest.approx(-m)
    assert sp == pytest.approx(-(h - a))
    # Derived from analytic margin/total, not raw MC means.
    assert (h, a) != (27.4, 20.1)


def test_publish_stashes_monte_carlo_under_diagnostics() -> None:
    pred: dict[str, Any] = {
        "ensemble": {
            "home_points": 27.4,
            "away_points": 20.1,
            "home_margin": 7.15,
            "total": 47.3,
            "home_spread": -7.15,
        }
    }
    publish_public_projection(pred)
    ens = pred["ensemble"]
    assert ens["public_projection"] is True
    diag = ens["diagnostics"]
    assert diag["monte_carlo_home_points"] == 27.4
    assert diag["monte_carlo_away_points"] == 20.1
    assert diag["analytic_home_margin"] == 7.15
    assert ens["home_spread"] == pytest.approx(-(ens["home_points"] - ens["away_points"]))
    # Idempotent: second publish keeps original MC stash.
    publish_public_projection(pred)
    assert pred["ensemble"]["diagnostics"]["monte_carlo_home_points"] == 27.4


@pytest.mark.usefixtures("pre_shrink_calibration")
def test_preview_probs_and_fire_use_calibrated_signal_not_raw_normal() -> None:
    game = {
        "game_id": "g1",
        "week": 9,
        "kickoff_utc": "2026-11-02T18:00:00+00:00",
        "home_team_id": "NE",
        "away_team_id": "GB",
    }
    cells: list[dict[str, Any]] = [
        {
            "segment": "FG",
            "market": "spread",
            "line": -3.5,
            "american_price": -110,
            "opposite_american_price": -110,
            "bookmaker": "pinnacle",
        },
        {
            "segment": "FG",
            "market": "total",
            "line": 45.5,
            "american_price": -110,
            "opposite_american_price": -110,
            "bookmaker": "pinnacle",
        },
        {
            "segment": "FG",
            "market": "moneyline",
            "line": None,
            "american_price": -165,
            "opposite_american_price": 140,
            "bookmaker": "pinnacle",
        },
    ]
    # Strong analytic lean home; deliberately mismatched MC means + shrunk Platt values.
    pred = {
        "model_id": "stats_ensemble_v5_joint",
        "ensemble": {
            "home_points": 24.0,
            "away_points": 24.0,  # MC means imply 0
            "home_margin": 7.0,
            "total": 48.0,
            "home_win_prob": 0.72,
        },
        "components": {"joint": {}},
        "market_comparison": {
            "home_spread": -3.5,
            "total": 45.5,
            "spread_edge_pts": 3.5,
            "total_edge_pts": 2.5,
            "platt_diagnostics": {
                "method": "platt_2018_2022_walk_forward_b0",
                "role": "diagnostics_only",
                "home_cover_prob": 0.51,  # nearly coin-flip if misused
                "over_prob": 0.51,
            },
            "calibrated": {
                "method": "platt_2018_2022_walk_forward_b0",
                "role": "diagnostics_only",
                "home_cover_prob": 0.51,
                "over_prob": 0.51,
            },
        },
        "staking_policy": "PASS_GATE_NOT_MET",
        # Explicit non-unproven status: fire may bucket the calibrated edge. The same
        # stats ensemble without this status is withheld below (fire 1).
        "projection_validation_status": "VALIDATED_VS_MARKET",
    }
    row = build_game_preview(game, cells, pred)
    assert row["predicted_home_score"] == 27.5
    assert row["predicted_away_score"] == 20.5
    assert row["predicted_margin"] == pytest.approx(7.0)
    assert row["model_margin"] == pytest.approx(7.0)
    assert row["model_spread"] == pytest.approx(-7.0)
    assert row["model_spread"] == pytest.approx(
        -(row["predicted_home_score"] - row["predicted_away_score"])
    )
    assert row["lean_vs_market_spread"] == -3.5
    assert row["lean_vs_market_side"] == "home_cover"
    assert row["probability_source"] == "platt_oof_shrunk_v1_2026_11_29"
    assert row["calibration_method"] == "platt_oof_shrunk_v1_2026_11_29"
    assert row["probability_combination"] == "market_logit_plus_calibrated_stats_signal"
    # 3.5-pt edge: the overconfident raw Normal says ~0.62; the walk-forward calibration
    # (CAL_COVER a=0.31386, sd=11.75) says sigmoid(0.31386 * 3.5 / 11.75) = 0.5234. At an
    # even (-110/-110) market the market-anchored value equals the calibrated one.
    assert row["raw_normal_home_cover_prob_diagnostic"] > 0.6
    assert row["home_cover_prob"] == pytest.approx(0.5234, abs=1e-4)
    assert row["stats_calibrated_home_cover_prob"] == row["home_cover_prob"]
    # The ensemble's own Platt block is still only a diagnostic, never the price.
    assert row["diagnostics"]["platt_home_cover_prob"] == 0.51
    assert row["best_edge_side"] == "home_cover"
    assert row["best_edge_prob"] == row["home_cover_edge_prob"]
    assert row["fire_rating"] == fire(row["home_cover_edge_prob"])
    assert row["fire_rating"] >= 2
    withheld = {k: v for k, v in pred.items() if k != "projection_validation_status"}
    blocked = build_game_preview(game, cells, withheld)
    assert blocked["home_cover_prob"] == row["home_cover_prob"]
    assert blocked["diagnostics"]["platt_home_cover_prob"] == 0.51
    assert blocked["fire_rating"] == 1
    # MC means preserved as diagnostics, not as public scores.
    assert row["diagnostics"]["monte_carlo_home_points"] == 24.0
    assert row["diagnostics"]["monte_carlo_away_points"] == 24.0
