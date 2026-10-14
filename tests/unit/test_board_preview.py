from typing import Any

from gbsv_nfl.pipeline.board_preview import build_game_preview, fire_rating

GAME = {
    "game_id": "g1",
    "week": 6,
    "kickoff_utc": "2026-10-16T00:15:00+00:00",
    "home_team_id": "DEN",
    "away_team_id": "SEA",
}


def _cell(market: str, line: float | None, price: int) -> dict[str, Any]:
    return {
        "segment": "FG",
        "market": market,
        "line": line,
        "american_price": price,
        "bookmaker": "pinnacle",
    }


CELLS = [_cell("spread", 2.5, -103), _cell("total", 40.5, -114), _cell("moneyline", None, 124)]


def test_fire_thresholds() -> None:
    assert [fire_rating(x) for x in (None, -0.1, 0.0099, 0.01, 0.025, 0.04, 0.06)] == [
        1,
        1,
        1,
        2,
        3,
        4,
        5,
    ]


def test_preview_with_calibrated_probs() -> None:
    pred = {
        "model_id": "stats_ensemble_v5_joint",
        "ensemble": {
            "home_points": 21.2,
            "away_points": 22.2,
            "home_margin": -0.88,
            "total": 43.4,
            "home_win_prob": 0.4689,
        },
        "components": {"joint": {}},
        "market_comparison": {
            "home_spread": 2.5,
            "total": 40.5,
            "spread_edge_pts": 1.62,
            "total_edge_pts": 2.9,
            "push_prob": 0.0,
            "calibrated": {"method": "platt", "home_cover_prob": 0.4887, "over_prob": 0.4781},
        },
        "staking_policy": "PASS_GATE_NOT_MET",
    }
    row = build_game_preview(GAME, CELLS, pred)
    assert row["status"] == "preview"
    assert row["away_cover_prob"] == 0.5113 and row["under_prob"] == 0.5219
    assert row["market_home_spread"] == 2.5 and row["market_home_ml"] == 124
    assert row["probs_calibrated"] is True
    assert 1 <= row["fire_rating"] <= 5
    assert row["best_edge_side"] in {"home_cover", "away_cover", "over", "under"}


def test_preview_without_prediction_or_market() -> None:
    row = build_game_preview(GAME, [], None)
    assert row["status"] == "preview" and row["fire_rating"] == 1
    assert row["home_cover_prob"] is None and row["best_edge_prob"] is None
