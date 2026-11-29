"""One canonical fire rating per market (``preview.fire_ratings``), 2026-11-22.

Gating is a status flag on the same rating, never a second number. Spread and total
each get their own rating instead of sharing the headline bucket.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.pipeline.board_fire import (
    MARKETS,
    OFFICIAL_ELIGIBLE,
    RESEARCH_ONLY,
    UNRATED,
    market_fire,
    publish_canonical_fire,
)
from gbsv_nfl.pipeline.board_preview import build_game_preview
from gbsv_nfl.pipeline.board_preview_segments import (
    attach_dashboard_preview,
    build_preview_segments,
)
from gbsv_nfl.pipeline.board_pricing import fire
from gbsv_nfl.pipeline.board_sides import publish_projection_sides
from gbsv_nfl.pipeline.board_stale import suppress_stale_edges
from gbsv_nfl.pipeline.fire_eligibility import fire_gate, is_fire_eligible

# Fixtures copied from test_fire_pick_alignment (no cross-test imports).
GAME = {
    "game_id": "g1",
    "week": 6,
    "kickoff_utc": "2026-10-16T00:15:00+00:00",
    "home_team_id": "DEN",
    "away_team_id": "SEA",
}
NOW = datetime(2026, 10, 16, 0, 0, tzinfo=UTC)
KICKOFF = datetime(2026, 10, 16, 0, 15, tzinfo=UTC)


def _cell(
    segment: str, market: str, line: float | None, price: int, opp: int | None
) -> dict[str, Any]:
    return {
        "segment": segment,
        "market": market,
        "line": line,
        "american_price": price,
        "opposite_american_price": opp,
        "bookmaker": "pinnacle",
        "quote_timestamp_utc": "2026-10-15T23:00:00+00:00",
    }


CELLS = [
    _cell("FG", "spread", 3.5, -110, -110),
    _cell("FG", "total", 40.0, -110, -110),
    _cell("FG", "moneyline", None, 300, -400),
]


def _stats_ensemble_pred(**extra: Any) -> dict[str, Any]:
    """Large FG edge. Default model is the live stats ensemble (unproven vs the line)."""
    pred: dict[str, Any] = {
        "model_id": "stats_ensemble_v5_joint",
        "ensemble": {
            "home_points": 30.0,
            "away_points": 18.0,
            "home_margin": 12.0,
            "total": 48.0,
            "home_win_prob": 0.82,
        },
        "components": {"joint": {}},
        "market_comparison": {"home_spread": 3.5, "total": 40.0},
        "staking_policy": "PASS_GATE_NOT_MET",
    }
    pred.update(extra)
    return pred


def _tt_obs(side: str, line: float, price: int, i: int) -> OddsObservation:
    dec = 1 + (price / 100 if price > 0 else 100 / -price)
    quoted = NOW - timedelta(minutes=5)
    return OddsObservation(
        observation_id=f"tt{i}",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="e",
        bookmaker="pinnacle",
        segment=Segment.FULL_GAME,
        market=Market.HOME_TEAM_TOTAL,
        side=side,
        line=line,
        american_price=price,
        decimal_price=dec,
        implied_probability_raw=1 / dec,
        provider_timestamp_utc=quoted,
        ingested_at_utc=quoted,
        is_live=False,
        raw_payload_ref="r",
        available_at_utc=quoted,
    )


def _with_team_total(preview: dict[str, Any], pred: dict[str, Any]) -> None:
    """Attach segments plus a two-way FG home team total far under the projection."""
    obs = (
        _tt_obs("Denver Broncos:Over", 22.5, -110, 1),
        _tt_obs("Denver Broncos:Under", 22.5, -110, 2),
    )
    segments = build_preview_segments(GAME, CELLS, pred, obs, NOW, KICKOFF)
    attach_dashboard_preview(preview, segments)


UNPROVEN = "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"


def _full(pred: dict[str, Any]) -> dict[str, Any]:
    preview = build_game_preview(GAME, CELLS, pred)
    _with_team_total(preview, pred)
    publish_projection_sides(preview)
    publish_canonical_fire(preview)
    return preview


def _nyj_lac_row(**extra: Any) -> dict[str, Any]:
    """Live FG row NYJ@LAC 2026-11-22 (spread edge 5.6%, total edge 1.4%)."""
    row: dict[str, Any] = {
        "model_id": "stats_ensemble_v5_joint",
        "predicted_home_score": 22.3,
        "predicted_away_score": 20.5,
        "spread_best_edge_side": "away_cover",
        "total_best_edge_side": "under",
        "best_edge_side": "away_cover",
        "best_edge_prob": 0.056,
        "home_cover_edge_prob": -0.056,
        "away_cover_edge_prob": 0.056,
        "over_edge_prob": -0.014,
        "under_edge_prob": 0.014,
        "moneyline_best_edge_side": "away_ml",
        "home_ml_edge_prob": -0.049,
        "away_ml_edge_prob": 0.049,
        "home_team_total_best_edge_side": "under",
        "home_team_total_over_edge_prob": -0.0487,
        "home_team_total_under_edge_prob": 0.0487,
        "away_team_total_best_edge_side": "push",
        "away_team_total_over_edge_prob": 0.0347,
        "away_team_total_under_edge_prob": -0.0347,
        # Legacy fields as served at 13:43 CST.
        "fire_rating": 1,
        "research_fire_rating": 3,
    }
    row.update(extra)
    return row


def test_spread_and_total_each_get_their_own_rating() -> None:
    row = _nyj_lac_row()
    publish_canonical_fire(row)
    fr = row["fire_ratings"]
    assert fr["spread"]["rating"] == 3 and fr["spread"]["side"] == "away_cover"
    # Legacy research_fire_rating (3) is the spread's bucket; the total edge is 1.4%.
    assert fr["total"]["rating"] == 1 and fr["total"]["side"] == "under"
    assert fr["moneyline"]["rating"] == 3
    assert fr["home_team_total"]["rating"] == 3
    assert fr["away_team_total"]["rating"] is None
    assert fr["away_team_total"]["reason"] == "PROJECTION_ON_LINE"


def test_gate_is_a_status_flag_not_a_second_rating() -> None:
    row = _nyj_lac_row()
    publish_canonical_fire(row)
    for m in ("spread", "total", "moneyline", "home_team_total"):
        v = row["fire_ratings"][m]
        assert v["status"] == RESEARCH_ONLY and v["official_eligible"] is False
        assert v["reason"] == UNPROVEN
        assert v["label"] == "Research only: model not proven against the line"
        assert set(v) == {
            "rating",
            "side",
            "edge_prob",
            "status",
            "official_eligible",
            "reason",
            "label",
        }


def test_validated_status_is_official_eligible_with_the_same_rating() -> None:
    row = _nyj_lac_row(projection_validation_status="VALIDATED_VS_MARKET")
    publish_canonical_fire(row)
    v = row["fire_ratings"]["spread"]
    assert v["rating"] == 3 and v["status"] == OFFICIAL_ELIGIBLE and v["official_eligible"]
    assert v["reason"] is None and v["label"] == "Official-eligible"


@pytest.mark.parametrize(
    ("extra", "market", "reason"),
    [
        (
            {"qb_integrity_status": "BLOCKED", "away_cover_edge_prob": None},
            "spread",
            "QB_DATA_QUALITY_BLOCK",
        ),
        (
            {"weather_integrity_status": "BLOCKED", "under_edge_prob": None},
            "total",
            "WEATHER_DATA_QUALITY_BLOCK",
        ),
        (
            {"stale_quote_markets": ["moneyline"], "away_ml_edge_prob": None},
            "moneyline",
            "STALE_QUOTE_GT_24H",
        ),
        ({"spread_best_edge_side": "no_line"}, "spread", "NO_LINE"),
        ({"total_best_edge_side": "no_prediction"}, "total", "NO_PREDICTION"),
        ({"away_cover_edge_prob": None}, "spread", "NO_TWO_SIDED_PRICE"),
    ],
)
def test_unrated_reasons(extra: dict[str, Any], market: str, reason: str) -> None:
    v = market_fire(_nyj_lac_row(**extra), market, segment="FG")
    assert v["rating"] is None and v["status"] == UNRATED and v["reason"] == reason
    assert v["official_eligible"] is False


def test_segments_without_validated_skill_are_unrated_not_rated_one() -> None:
    preview = _full(_stats_ensemble_pred())
    for seg in ("1H", "1Q"):
        row = preview["segments"][seg]
        assert row["research_fire_rating"] == 1  # legacy
        for v in row["fire_ratings"].values():
            assert v["rating"] is None and v["status"] == UNRATED
            assert v["reason"] in {"NO_VALIDATED_SKILL", "NO_LINE"}


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_full_preview_canonical_matches_one_formula_and_legacy_fields() -> None:
    """Every FG market: rating == fire(edge of the published side); legacy agrees."""
    pred = _stats_ensemble_pred()
    preview = _full(pred)
    fr = preview["fire_ratings"]
    assert set(fr) == set(MARKETS)
    for m, (side_key, _allowed, edge_key, target) in MARKETS.items():
        v = fr[m]
        if v["rating"] is None:
            continue
        side = preview[side_key]
        assert v["side"] == side
        assert v["rating"] == fire(preview[edge_key(side)])
        assert v["official_eligible"] == is_fire_eligible(preview, segment="FG", target=target)
    # Legacy research fields equal the canonical rating for the markets they cover.
    assert preview["research_moneyline_fire_rating"] == fr["moneyline"]["rating"]
    assert preview["research_home_team_total_fire_rating"] == fr["home_team_total"]["rating"]
    headline = max(r for r in (fr["spread"]["rating"], fr["total"]["rating"]) if r is not None)
    assert preview["research_fire_rating"] == headline
    # Legacy official fields are the canonical rating when eligible, else 1.
    assert fr["moneyline"]["status"] == RESEARCH_ONLY
    assert preview["moneyline_fire_rating"] == 1
    assert preview["fire_ratings_schema"] == "fire_ratings_v1"
    assert "board_pricing.fire" in preview["fire_rating_method"]


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_full_preview_eligible_legacy_official_equals_canonical() -> None:
    preview = _full(
        _stats_ensemble_pred(
            projection_validation_status="VALIDATED_VS_MARKET", model_quality="candidate_v1"
        )
    )
    fr = preview["fire_ratings"]
    assert fr["moneyline"]["status"] == OFFICIAL_ELIGIBLE
    assert preview["moneyline_fire_rating"] == fr["moneyline"]["rating"] == 5
    assert preview["home_team_total_fire_rating"] == fr["home_team_total"]["rating"]


@pytest.mark.usefixtures("pre_shrink_calibration")
def test_stale_spread_quote_no_longer_erases_the_total_rating() -> None:
    preview = build_game_preview(GAME, CELLS, _stats_ensemble_pred())
    cells = [
        {
            **c,
            "availability": "AVAILABLE",
            "quote_timestamp_utc": (NOW - timedelta(hours=30)).isoformat()
            if c["market"] == "spread"
            else NOW.isoformat(),
        }
        for c in CELLS
    ]
    suppress_stale_edges(preview, cells, NOW)
    publish_projection_sides(preview)
    publish_canonical_fire(preview)
    assert preview["research_fire_rating"] is None  # legacy headline is erased
    fr = preview["fire_ratings"]
    assert fr["spread"]["rating"] is None and fr["spread"]["reason"] == "STALE_QUOTE_GT_24H"
    assert fr["total"]["rating"] == fire(preview[f"{preview['total_best_edge_side']}_edge_prob"])


def test_fire_gate_reasons_match_is_fire_eligible() -> None:
    row = _nyj_lac_row()
    assert fire_gate(row, segment="FG", target="home_cover") == (False, UNPROVEN)
    assert fire_gate(row, segment="1H", target="home_cover") == (False, "NO_VALIDATED_SKILL")
    assert fire_gate(None, segment="FG", target="over") == (False, "NO_RECORD")
    assert fire_gate({"model_id": "validated_v1"}, segment="FG", target="over") == (True, None)


# --- 2026-11-22 follow-up: no positive edge, and pricing the displayed line ---------


def test_projected_side_without_positive_edge_is_unrated_not_one() -> None:
    """MIN@SF FG spread: projection 0.4 pts past the line but edge -0.0004 at the price."""
    row = _nyj_lac_row(
        spread_best_edge_side="home_cover",
        home_cover_edge_prob=-0.0004,
        away_cover_edge_prob=0.0004,
    )
    v = market_fire(row, "spread", segment="FG")
    assert v["rating"] is None and v["status"] == UNRATED
    assert v["reason"] == "NO_POSITIVE_EDGE" and v["edge_prob"] == -0.0004
    assert v["side"] == "home_cover"  # the side is not flipped; only the rating is withheld
    assert v["label"] == "Not rated: no positive edge at this price"
    zero = market_fire(_nyj_lac_row(away_cover_edge_prob=0.0), "spread", segment="FG")
    assert zero["rating"] is None and zero["reason"] == "NO_POSITIVE_EDGE"
    small = market_fire(_nyj_lac_row(away_cover_edge_prob=0.005), "spread", segment="FG")
    assert small["rating"] == 1 and small["status"] == RESEARCH_ONLY


def _tt(book: str, side: str, line: float, price: int, i: int) -> OddsObservation:
    obs = _tt_obs(side, line, price, i)
    return obs.model_copy(update={"bookmaker": book, "observation_id": f"{book}{i}"})


def _tt_market(cell: dict[str, Any]) -> dict[str, Any] | None:
    from gbsv_nfl.domain.markets import Market
    from gbsv_nfl.pipeline.board_preview_segments import _market

    quotes = [
        _tt("betmgm", "Denver Broncos:Over", 20.5, -108, 1),
        _tt("betmgm", "Denver Broncos:Under", 20.5, -110, 2),
        _tt("draftkings", "Denver Broncos:Over", 20.5, -110, 3),
        _tt("draftkings", "Denver Broncos:Under", 20.5, -110, 4),
        _tt("pinnacle", "Denver Broncos:Over", 21.5, 115, 5),
        _tt("pinnacle", "Denver Broncos:Under", 21.5, -133, 6),
    ]
    return _market(quotes, Market.HOME_TEAM_TOTAL, "DEN", "SEA", cell)


def test_team_total_is_priced_at_the_displayed_cell_line_and_book() -> None:
    """MIN@SF away team total: board shows pinnacle 21.5; preview priced betmgm 20.5."""
    mkt = _tt_market({"bookmaker": "pinnacle", "line": 21.5, "american_price": 115})
    assert mkt is not None
    assert mkt["line"] == 21.5 and mkt["bookmaker"] == "pinnacle"
    assert (mkt["price_a"], mkt["price_b"]) == (115, -133)


def test_falls_back_to_consensus_line_when_cell_book_has_no_pair_there() -> None:
    mkt = _tt_market({"bookmaker": "fanduel", "line": 22.5, "american_price": 100})
    assert mkt is not None and mkt["line"] == 20.5
    no_cell = _tt_market({})
    assert no_cell is not None and no_cell["line"] == 20.5
