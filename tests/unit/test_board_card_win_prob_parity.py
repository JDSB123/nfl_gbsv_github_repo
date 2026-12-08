"""Board and pick card must show one identical FG win probability (calibrated)."""

from __future__ import annotations

import json

import azure.functions as func
import pytest

from function_app import fetch_nfl
from gbsv_nfl.evaluation.stats_card_source import (
    ML_FROM_BOARD,
    overlay_stats_predictions,
    stats_projection,
)
from gbsv_nfl.pipeline.board_preview_segments import align_fg_win_probs, attach_dashboard_preview

PREVIEW = {
    "model_id": "stats_ensemble_v5_joint",
    "predicted_home_score": 24.0,
    "predicted_away_score": 21.0,
    "home_win_prob": 0.4854,
    "market_home_ml_prob": 0.52,
    "home_ml_edge_prob": -0.0346,
}


@pytest.mark.usefixtures("pre_round2_fg_moneyline")
def test_away_win_prob_is_complement_and_edges_use_calibrated_prob() -> None:
    preview = dict(PREVIEW)
    segments = {
        "fg": {
            "moneyline": {
                "away_win_prob": 0.5057,  # stale analytic value must not survive
                "market_away_ml_prob": 0.48,
                "away_ml_edge_prob": 0.0257,
            }
        }
    }
    attach_dashboard_preview(preview, segments)
    assert preview["home_win_prob"] == 0.4854
    assert preview["away_win_prob"] == 0.5146
    assert preview["home_win_prob"] + preview["away_win_prob"] == 1.0
    assert preview["home_ml_edge_prob"] == round(0.4854 - 0.52, 4)
    assert preview["away_ml_edge_prob"] == round(0.5146 - 0.48, 4)


def test_align_without_market_leaves_edges_none() -> None:
    preview = {"home_win_prob": 0.7}
    align_fg_win_probs(preview)
    assert preview["away_win_prob"] == 0.3
    assert preview["home_ml_edge_prob"] is None and preview["away_ml_edge_prob"] is None


def test_align_noop_without_home_prob() -> None:
    preview = {"away_win_prob": 0.4}
    align_fg_win_probs(preview)
    assert preview == {"away_win_prob": 0.4}


def test_card_fg_moneyline_equals_board_home_win_prob() -> None:
    proj = stats_projection(PREVIEW, "FG", "moneyline")
    assert proj is not None
    assert proj["p_calibrated"] == PREVIEW["home_win_prob"]
    assert proj["probability_method"] == ML_FROM_BOARD
    board = {"games": [{"game": {"game_id": "g1"}, "preview": PREVIEW}]}
    out = overlay_stats_predictions(
        {"g1": {"home_win": {"model_kind": "classification", "p_calibrated": 0.9}}},
        board,
        ["g1"],
    )
    assert out["g1"]["home_win"]["p_calibrated"] == PREVIEW["home_win_prob"]


def test_card_segment_moneyline_still_from_segment_score() -> None:
    preview = {
        **PREVIEW,
        "segments": {"1H": {"predicted_home_score": 12.0, "predicted_away_score": 10.0}},
    }
    proj = stats_projection(preview, "1H", "moneyline")
    assert proj is not None and proj["probability_method"] != ML_FROM_BOARD


def test_fetch_nfl_get_is_rejected_without_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app

    def boom(_req: func.HttpRequest) -> func.HttpResponse:  # pragma: no cover - must not run
        raise AssertionError("GET must not start a board run")

    monkeypatch.setattr(function_app, "_fetch_nfl_response", boom)
    resp = fetch_nfl(func.HttpRequest(method="GET", url="https://localhost/fetch/nfl", body=b""))
    assert resp.status_code == 405
    assert resp.headers.get("Allow") == "POST"
    assert "POST-only" in json.loads(resp.get_body())["error"]


@pytest.mark.usefixtures("pre_round2_fg_moneyline")
def test_fg_moneyline_pick_and_fire_follow_calibrated_prob() -> None:
    from gbsv_nfl.pipeline.board_preview_segments import align_fg_win_probs

    # NE @ CHI 2026-10-22: CHI 0.4427 calibrated vs market 0.5917 -> NE ML is the edge.
    preview: dict[str, object] = {"home_win_prob": 0.4427, "market_home_ml_prob": 0.5917}
    align_fg_win_probs(preview)
    assert preview["moneyline_best_edge_side"] == "away_ml"
    assert preview["away_ml_edge_prob"] == round(0.5573 - 0.4083, 4)
    assert preview["moneyline_fire_rating"] == 5
    no_market: dict[str, object] = {"home_win_prob": 0.6}
    align_fg_win_probs(no_market)
    assert no_market["moneyline_best_edge_side"] is None
    assert no_market["moneyline_fire_rating"] == 1


@pytest.mark.usefixtures("pre_round2_fg_moneyline")
def test_fg_moneyline_never_names_the_projected_loser() -> None:
    from gbsv_nfl.pipeline.board_preview_segments import align_fg_win_probs

    # DAL @ SEA 2026-12-07 shape: SEA projected to win (0.66) but priced at 0.71, so only the
    # away side (DAL) has a positive edge. Owner rule 2026-12-08: no side, fire 1.
    preview: dict[str, object] = {"home_win_prob": 0.66, "market_home_ml_prob": 0.71}
    align_fg_win_probs(preview)
    assert isinstance(preview["away_ml_edge_prob"], float) and preview["away_ml_edge_prob"] > 0
    assert preview["moneyline_best_edge_side"] is None
    assert preview["moneyline_fire_rating"] == 1
    assert preview["moneyline_best_edge_side_overridden_edge_side"] == "away_ml"  # audit only
