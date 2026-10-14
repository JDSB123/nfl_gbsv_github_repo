from typing import Any

import pytest

from gbsv_nfl.pipeline.board_preview import build_game_preview, fire_rating, no_vig

GAME = {
    "game_id": "g1",
    "week": 6,
    "kickoff_utc": "2026-10-16T00:15:00+00:00",
    "home_team_id": "DEN",
    "away_team_id": "SEA",
}


def _cell(market: str, line: float | None, price: int, opp: int | None) -> dict[str, Any]:
    return {
        "segment": "FG",
        "market": market,
        "line": line,
        "american_price": price,
        "opposite_american_price": opp,
        "bookmaker": "pinnacle",
    }


CELLS = [
    _cell("spread", 2.5, -103, -107),
    _cell("total", 40.5, -114, 104),
    _cell("moneyline", None, 124, -134),
]


def _pred(push: float = 0.0, spread_edge: float = 1.62, total_edge: float = 2.9) -> dict[str, Any]:
    return {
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
            "spread_edge_pts": spread_edge,
            "total_edge_pts": total_edge,
            "push_prob": push,
            "home_cover_prob": 0.55,
            "over_prob": 0.58,
            "under_prob": 0.41,
        },
        "staking_policy": "PASS_GATE_NOT_MET",
    }


def test_fire_thresholds() -> None:
    got = [fire_rating(x) for x in (None, -0.1, 0.0089, 0.009, 0.016, 0.025, 0.037)]
    assert got == [1, 1, 1, 2, 3, 4, 5]


def test_two_way_no_vig_and_fallback() -> None:
    p, method = no_vig(-110, -110)
    assert method == "two_way" and p == pytest.approx(0.5)
    p, method = no_vig(-114, 104)
    assert method == "two_way" and p is not None and 0.5 < p < 0.535
    p, method = no_vig(-110, None)
    assert method == "one_sided_approx" and p == pytest.approx(110 / 210 - 0.0125)


def test_symmetric_probs_with_push() -> None:
    row = build_game_preview(GAME, CELLS, _pred(push=0.06))
    assert row["home_cover_prob"] + row["away_cover_prob"] + row["push_prob"] == pytest.approx(
        1.0, abs=2e-4
    )
    assert row["over_prob"] + row["under_prob"] + row["total_push_prob"] == pytest.approx(
        1.0, abs=2e-4
    )
    assert row["market_devig_method"] == "two_way"


def test_zero_edge_is_coin_flip() -> None:
    row = build_game_preview(GAME, CELLS, _pred(spread_edge=0.0, total_edge=0.0))
    assert row["home_cover_prob"] == pytest.approx(0.5)
    assert row["over_prob"] == pytest.approx(row["under_prob"] + 0.0, abs=0.011)


def test_preview_without_prediction_or_market() -> None:
    row = build_game_preview(GAME, [], None)
    assert row["status"] == "preview" and row["fire_rating"] == 1
    assert row["home_cover_prob"] is None and row["best_edge_prob"] is None
