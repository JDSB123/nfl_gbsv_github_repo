"""Board summary, board market comparison and card price one quote per run (WAS@SF 52.0 vs 51.5)."""

from __future__ import annotations

from typing import Any

from gbsv_nfl.evaluation.stats_card_source import overlay_stats_predictions
from gbsv_nfl.pipeline.board import _align_market_comparison
from gbsv_nfl.pipeline.board_preview import build_game_preview

GAME = {"game_id": "g1", "home_team_id": "SF", "away_team_id": "WAS"}


def _cell(market: str, line: float | None, seg: str = "FG") -> dict[str, Any]:
    return {
        "segment": seg,
        "market": market,
        "line": line,
        "american_price": -106,
        "opposite_american_price": -106,
        "bookmaker": "pinnacle",
    }


def _pred() -> dict[str, Any]:
    return {
        "model_id": "stats_ensemble_v5_joint",
        "ensemble": {"home_margin": 7.0, "total": 49.1, "home_win_prob": 0.7},
        "components": {"joint": {}},
        # schedule lines (stale) differ from the board's displayed quote
        "market_comparison": {
            "home_spread": -7.0,
            "total": 51.5,
            "total_edge_pts": -2.4,
            "over_prob": 0.4,
            "calibrated": {"over_prob": 0.3},
        },
    }


def test_board_summary_comparison_and_card_share_one_quote() -> None:
    cells = [_cell("spread", -7.5), _cell("total", 52.0), _cell("moneyline", None)]
    pred = _pred()
    _align_market_comparison(pred, cells)
    preview = build_game_preview(GAME, cells, pred)
    cmp = pred["market_comparison"]
    assert preview["market_total"] == cmp["total"] == 52.0
    assert preview["market_home_spread"] == cmp["home_spread"] == -7.5
    assert preview["total_edge_pts"] == cmp["total_edge_pts"] == -2.9
    assert cmp["schedule_total"] == 51.5 and "over_prob" not in cmp

    board = {"games": [{"game": GAME, "preview": preview}]}
    artifact = {
        "g1": {
            "over": {"model_kind": "regression", "line_used": 51.5},
            "home_cover": {"model_kind": "regression", "line_used": -7.0},
            "home_win": {"model_kind": "classification", "line_used": 1.3},
        }
    }
    card = overlay_stats_predictions(artifact, board, ["g1"])["g1"]
    assert card["over"]["line_used"] == preview["market_total"] == 52.0
    assert card["home_cover"]["line_used"] == preview["market_home_spread"] == -7.5
    assert card["home_win"]["line_used"] is None
    assert card["over"]["artifact_line_used"] == 51.5


def test_card_segment_lines_follow_board_segments() -> None:
    preview = {
        "model_id": "stats_ensemble_v5_joint",
        "predicted_home_score": 28.0,
        "predicted_away_score": 21.0,
        "market_total": 52.0,
        "segments": {
            "1Q": {
                "predicted_home_score": 5.6,
                "predicted_away_score": 4.1,
                "market_home_spread": -2.5,
                "market_total": 10.5,
                "home_team_total_line": 6.5,
            }
        },
    }
    board = {"games": [{"game": GAME, "preview": preview}]}
    artifact = {
        "g1": {
            "home_cover_1q": {"line_used": -3.0},
            "over_1q": {"line_used": 10.0},
            "home_team_total_1q": {"line_used": 6.5},
        }
    }
    card = overlay_stats_predictions(artifact, board, ["g1"])["g1"]
    assert card["home_cover_1q"]["line_used"] == -2.5
    assert card["over_1q"]["line_used"] == 10.5
    assert card["home_team_total_1q"]["line_used"] == 6.5


def test_align_noop_without_prediction() -> None:
    _align_market_comparison(None, [_cell("total", 52.0)])
