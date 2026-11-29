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


def test_two_way_no_vig_requires_both_sides() -> None:
    p, method = no_vig(-110, -110)
    assert method == "two_way" and p == pytest.approx(0.5)
    p, method = no_vig(-114, 104)
    assert method == "two_way" and p is not None and 0.5 < p < 0.535
    p, method = no_vig(-110, None)
    assert method is None and p is None


def test_symmetric_probs_with_push() -> None:
    row = build_game_preview(GAME, CELLS, _pred(push=0.06))
    assert row["home_cover_prob"] + row["away_cover_prob"] + row["push_prob"] == pytest.approx(
        1.0, abs=2e-4
    )
    assert row["over_prob"] + row["under_prob"] + row["total_push_prob"] == pytest.approx(
        1.0, abs=2e-4
    )
    assert row["market_devig_method"] == "two_way"


def test_zero_edge_is_market_probability_and_no_edge() -> None:
    pred = _pred()
    pred["ensemble"].update(home_margin=-2.5, total=40.5)  # projection exactly on the lines
    row = build_game_preview(GAME, CELLS, pred)
    # No stats signal at the line: the value probability is the market's, edge 0.
    assert row["home_cover_edge_prob"] == pytest.approx(0.0, abs=1e-4)
    assert row["over_edge_prob"] == pytest.approx(0.0, abs=1e-4)
    assert row["stats_calibrated_home_cover_prob"] == pytest.approx(0.5)
    assert row["stats_calibrated_over_prob"] == pytest.approx(0.5)
    assert row["fire_rating"] == 1


def test_preview_without_prediction_or_market() -> None:
    row = build_game_preview(GAME, [], None)
    assert row["status"] == "preview" and row["fire_rating"] == 1
    assert row["home_cover_prob"] is None and row["best_edge_prob"] is None


def _game_with(margin: float, total: float, over: int = -102, under: int = -118) -> dict[str, Any]:
    cells = [
        _cell("spread", 2.5, -110, -110),
        _cell("total", 51.5, over, under),
        _cell("moneyline", None, 124, -134),
    ]
    pred = _pred()
    pred["ensemble"].update(home_margin=margin, total=total)
    return build_game_preview(GAME, cells, pred)


@pytest.mark.usefixtures("pre_shrink_calibration")
def test_projection_under_line_never_shows_over_edge() -> None:
    # ARI@LAR: projected 49.4 vs 51.5. The market leans Under (no-vig over < 0.5).
    row = _game_with(margin=-2.5, total=49.4, over=-102, under=-118)
    assert row["over_prob"] < 0.5 and row["total_edge_pts"] == pytest.approx(-2.1)
    assert row["over_edge_prob"] < 0
    assert row["best_edge_side"] != "over"


def test_shown_side_follows_projection_and_tiny_edge_is_no_fire() -> None:
    # Projection 0.2 under; the market already prices Under heavily. The calibrated
    # signal is tiny, so the edge stays on the projected (Under) side and ~0: fire 1.
    row = _game_with(margin=-2.5, total=51.3, over=120, under=-150)
    assert row["total_edge_pts"] < 0
    assert 0 <= row["under_edge_prob"] < 0.001 and row["over_edge_prob"] <= 0
    assert row["best_edge_side"] in (None, "under") and row["fire_rating"] == 1


def test_no_skill_totals_never_show_a_phantom_edge_from_the_market_lean() -> None:
    # Raw Normal would say P(over) ~0.39 here; the calibrated totals signal is ~flat
    # (CAL_OVER a=0.033), so the value probability stays at the market's and the
    # "edge" cannot come from the book's -102/-118 lean alone.
    row = _game_with(margin=-2.5, total=49.4, over=-102, under=-118)
    assert row["raw_normal_over_prob_diagnostic"] < 0.45
    assert abs(row["over_edge_prob"]) < 0.002 and abs(row["under_edge_prob"]) < 0.002
    assert row["fire_rating"] == 1


def test_prices_against_displayed_line() -> None:
    row = _game_with(margin=1.0, total=55.0)
    assert row["market_home_spread"] == 2.5 and row["spread_edge_pts"] == pytest.approx(3.5)
    assert row["market_total"] == 51.5 and row["total_edge_pts"] == pytest.approx(3.5)


def test_fire_monotone_in_edge() -> None:
    from gbsv_nfl.pipeline.board_pricing import fire

    edges = [i / 1000 for i in range(0, 200)]
    ratings = [fire(e) for e in edges]
    assert ratings == sorted(ratings) and fire(0.5, consistent=False) == 1


def test_moneyline_uses_normal_public_margin_and_keeps_platt_diagnostic() -> None:
    import math

    from gbsv_nfl.pipeline.board_pricing import FG_SIGMA_MARGIN

    pred = _pred()
    row = build_game_preview(GAME, CELLS, pred)
    expected = 0.5 * (1 + math.erf(row["predicted_margin"] / (FG_SIGMA_MARGIN * math.sqrt(2))))
    assert row["home_win_prob"] == pytest.approx(expected, abs=0.00005)
    assert row["home_win_prob_method"] == "normal_public_margin"
    assert row["platt_home_win_prob_diagnostic"] == 0.4689
