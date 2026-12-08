"""Every displayed line publishes a side from predicted score vs line (never default home)."""

from __future__ import annotations

from typing import Any

from gbsv_nfl.pipeline.board_sides import NO_LINE, publish_projection_sides


def _bal_at_buf() -> dict[str, Any]:
    # Future-week game: 6-week-old quote, so board_stale nulled every edge/side.
    return {
        "predicted_home_score": 27.0,
        "predicted_away_score": 21.26,
        "predicted_margin": 5.74,
        "predicted_total": 48.26,
        "market_home_spread": -2.5,
        "market_total": 51.5,
        "market_home_ml": -154,
        "market_away_ml": 130,
        "best_edge_side": None,
        "moneyline_best_edge_side": None,
        "home_team_total_line": 26.5,
        "away_team_total_line": 24.5,
        "predicted_home_team_score": 27.0,
        "predicted_away_team_score": 21.26,
        "home_team_total_best_edge_side": None,
        "away_team_total_best_edge_side": None,
        "segments": {
            "1H": {
                "predicted_home_score": 12.0,
                "predicted_away_score": 13.0,
                "market_home_spread": 1.5,
                "market_total": 23.5,
                "market_home_ml": 105,
                "market_away_ml": -125,
                "best_edge_side": None,
                "moneyline_best_edge_side": None,
            },
            "1Q": {
                "predicted_home_score": 4.0,
                "predicted_away_score": 3.5,
                "market_home_spread": None,
                "market_total": None,
                "best_edge_side": None,
                "moneyline_best_edge_side": None,
            },
        },
    }


def test_sides_published_when_edges_withheld() -> None:
    p = _bal_at_buf()
    publish_projection_sides(p)
    assert p["spread_side"] == "home_cover"  # 5.74 - 2.5 > 0
    assert p["total_side"] == "under"  # 48.26 < 51.5
    assert p["best_edge_side"] == "home_cover"
    assert p["best_edge_side_basis"] == "projection_vs_line"
    assert p["moneyline_best_edge_side"] == "home_ml"
    assert p["home_team_total_best_edge_side"] == "over"
    assert p["away_team_total_best_edge_side"] == "under"
    h1 = p["segments"]["1H"]
    assert h1["best_edge_side"] == "home_cover"  # margin -1 + 1.5 > 0
    assert h1["moneyline_best_edge_side"] == "away_ml"
    assert h1["total_side"] == "over"


def test_no_line_is_no_line_not_home() -> None:
    p = _bal_at_buf()
    publish_projection_sides(p)
    q1 = p["segments"]["1Q"]
    assert q1["best_edge_side"] == NO_LINE
    assert q1["moneyline_best_edge_side"] == NO_LINE
    assert q1["home_team_total_best_edge_side"] == NO_LINE
    assert q1["best_edge_side_basis"] == NO_LINE


def test_edge_based_side_is_kept() -> None:
    p = _bal_at_buf()
    p["best_edge_side"] = "under"
    p["moneyline_best_edge_side"] = "home_ml"
    publish_projection_sides(p)
    assert p["best_edge_side"] == "under"
    assert p["best_edge_side_basis"] == "edge"
    assert p["moneyline_best_edge_side_basis"] == "edge"


def test_line_without_prediction_is_never_home() -> None:
    p: dict[str, Any] = {"market_home_spread": -3.0, "market_total": 44.0, "best_edge_side": None}
    publish_projection_sides(p)
    assert p["best_edge_side"] == "no_prediction"
    assert p["moneyline_best_edge_side"] == NO_LINE  # no ML prices displayed
    assert p["spread_side"] == "no_prediction"


def test_dedicated_spread_and_total_side_fields() -> None:
    p = _bal_at_buf()
    publish_projection_sides(p)
    # Headline stays the spread (backward compatible); the total side is not lost.
    assert p["best_edge_side"] == "home_cover"
    assert p["spread_best_edge_side"] == "home_cover"
    assert p["spread_best_edge_side_basis"] == "projection_vs_line"
    assert p["total_best_edge_side"] == "under"
    assert p["total_best_edge_side_basis"] == "projection_vs_line"
    assert p["segments"]["1H"]["total_best_edge_side"] == "over"  # 25.0 > 23.5
    assert p["segments"]["1Q"]["total_best_edge_side"] == NO_LINE


def test_edge_based_headline_side_is_kept_for_its_market() -> None:
    p = _bal_at_buf()
    p["best_edge_side"] = "under"  # edge path chose the total
    publish_projection_sides(p)
    assert p["total_best_edge_side"] == "under"
    assert p["total_best_edge_side_basis"] == "edge"
    assert p["spread_best_edge_side"] == "home_cover"
    assert p["spread_best_edge_side_basis"] == "projection_vs_line"


def test_moneyline_side_is_the_projected_winner_never_the_value_underdog() -> None:
    # IND @ MIN 2026-10-23: model makes MIN a 67.5% favourite; the displayed -286/+241 prices
    # MIN at 71.6% no-vig. Value alone would back IND, which the predicted score says loses.
    # Owner rule 2026-12-08: the side is the projected winner (MIN); its edge is negative,
    # so the market goes unrated instead of naming IND.
    row: dict[str, Any] = {
        "predicted_home_score": 25.2,
        "predicted_away_score": 19.3,
        "home_win_prob": 0.6751,
        "market_home_ml": -286,
        "market_away_ml": 241,
        "market_home_ml_prob": 0.7164,
        "moneyline_best_edge_side": None,
    }
    publish_projection_sides(row)
    assert row["moneyline_side"] == "home_ml"
    assert row["moneyline_best_edge_side"] == "home_ml"
    # A stale or separately calibrated probability cannot override the public margin.
    row2 = dict(row, home_win_prob=0.20, moneyline_best_edge_side=None)
    publish_projection_sides(row2)
    assert row2["moneyline_side"] == "home_ml"


def test_an_edge_side_against_the_predicted_score_is_replaced() -> None:
    # DAL @ SEA 2026-12-07: SEA projected 27.4-21.7; DAL +229 carried a value edge. The
    # published side is SEA's, and the overridden value side is kept only for audit.
    row: dict[str, Any] = {
        "predicted_home_score": 27.4,
        "predicted_away_score": 21.7,
        "market_home_ml": -280,
        "market_away_ml": 229,
        "moneyline_best_edge_side": "away_ml",
    }
    publish_projection_sides(row)
    assert row["moneyline_best_edge_side"] == "home_ml"
    assert row["moneyline_best_edge_side_basis"] == "projection_vs_line"
    assert row["moneyline_best_edge_side_overridden_edge_side"] == "away_ml"


def test_moneyline_side_follows_the_sign_of_the_margin_whatever_the_price() -> None:
    from gbsv_nfl.pipeline.board_sides import projection_sides

    for margin, p_market in ((3.0, 0.60), (3.0, 0.70), (-3.0, 0.30), (-3.0, 0.40)):
        side = projection_sides(
            {
                "predicted_margin": margin,
                # Deliberately wrong: this input must not affect the public side.
                "home_win_prob": 0.99,
                "market_home_ml": -150,
                "market_away_ml": 130,
                "market_home_ml_prob": p_market,
            }
        )["moneyline_side"]
        assert side == ("home_ml" if margin > 0 else "away_ml")


def test_projection_on_the_line_clears_a_directional_edge_side() -> None:
    from gbsv_nfl.pipeline.board_fire import market_fire

    # Spread projection exactly on the line (margin 3 vs home -3): no side favoured. A stale
    # edge side must not survive as a rated pick.
    row: dict[str, Any] = {
        "predicted_home_score": 24.0,
        "predicted_away_score": 21.0,
        "market_home_spread": -3.0,
        "market_total": 41.0,
        "spread_best_edge_side": "home_cover",
        "home_cover_edge_prob": 0.04,
        "best_edge_side": "over",
    }
    publish_projection_sides(row)
    assert row["spread_best_edge_side"] == "push"
    assert row["spread_best_edge_side_overridden_edge_side"] == "home_cover"
    assert market_fire(row, "spread", segment="FG")["rating"] is None
    # The headline keeps only a side that agrees with its own market: 45 > 41 is over.
    assert row["best_edge_side"] == "over"
    row2 = dict(row, market_total=48.0, best_edge_side="over", spread_best_edge_side="home_cover")
    publish_projection_sides(row2)
    assert row2["best_edge_side"] == "push"  # over contradicts the under projection
