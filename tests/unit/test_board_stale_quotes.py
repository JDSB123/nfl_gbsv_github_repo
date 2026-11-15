"""Edges and fire ratings are suppressed when the displayed quote is > 24h old."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.pipeline.board_stale import suppress_stale_edges

NOW = datetime(2026, 10, 19, 21, 0, tzinfo=UTC)


def _cell(seg: str, market: str, age_h: float) -> dict[str, Any]:
    return {
        "segment": seg,
        "market": market,
        "availability": "AVAILABLE",
        "quote_timestamp_utc": (NOW - timedelta(hours=age_h)).isoformat(),
        "edge": 0.05,
        "expected_value": 0.1,
        "warnings": [],
    }


def _preview() -> dict[str, Any]:
    row = {
        "predicted_total": 49.1,
        "market_total": 52.0,
        "total_edge_pts": -2.9,
        "over_edge_prob": -0.1,
        "under_edge_prob": 0.1,
        "spread_edge_pts": 0.4,
        "home_cover_edge_prob": 0.02,
        "best_edge_side": "under",
        "best_edge_prob": 0.1,
        "fire_rating": 5,
        "home_team_total_edge_pts": 1.0,
        "home_team_total_fire_rating": 4,
    }
    return {**row, "segments": {"1H": dict(row), "1Q": dict(row)}}


def test_fresh_quotes_untouched() -> None:
    p = _preview()
    cells = [_cell("FG", "total", 2), _cell("1H", "total", 23.9)]
    assert suppress_stale_edges(p, cells, NOW) == {}
    assert p["fire_rating"] == 5 and p["segments"]["1H"]["total_edge_pts"] == -2.9
    assert cells[0]["edge"] == 0.05


def test_stale_total_suppresses_edge_and_fire_only_for_that_segment() -> None:
    p = _preview()
    cells = [_cell("FG", "total", 30), _cell("FG", "spread", 1), _cell("1H", "total", 1)]
    stale = suppress_stale_edges(p, cells, NOW)
    assert stale == {"FG": {"total"}}
    assert p["total_edge_pts"] is None and p["under_edge_prob"] is None
    assert p["fire_rating"] is None and p["best_edge_side"] is None
    assert p["stale_quote_markets"] == ["total"]
    assert p["spread_edge_pts"] == 0.4  # fresh market keeps its edge
    assert p["home_team_total_fire_rating"] == 4
    assert p["predicted_total"] == 49.1 and p["market_total"] == 52.0
    assert p["segments"]["1H"]["fire_rating"] == 5
    assert cells[0]["edge"] is None and "STALE_QUOTE_GT_24H" in cells[0]["warnings"]
    assert cells[1]["edge"] == 0.05


def test_stale_quote_nulls_research_fire_with_official_fire() -> None:
    p = _preview()
    p["research_fire_rating"] = 5
    p["research_moneyline_fire_rating"] = 4
    p["moneyline_fire_rating"] = 4
    p["research_home_team_total_fire_rating"] = 3
    p["segments"]["1Q"]["research_fire_rating"] = 5
    p["segments"]["1Q"]["research_home_team_total_fire_rating"] = 3
    suppress_stale_edges(
        p,
        [
            _cell("FG", "spread", 30),
            _cell("FG", "moneyline", 30),
            _cell("1Q", "home_team_total", 30),
        ],
        NOW,
    )
    assert p["fire_rating"] is None and p["research_fire_rating"] is None
    assert p["moneyline_fire_rating"] is None
    assert p["research_moneyline_fire_rating"] is None
    assert p["home_team_total_fire_rating"] == 4
    assert p["research_home_team_total_fire_rating"] == 3
    q = p["segments"]["1Q"]
    assert q["research_home_team_total_fire_rating"] is None
    assert q["home_team_total_fire_rating"] is None
    assert q["fire_rating"] == 5 and q["research_fire_rating"] == 5


def test_stale_team_total_in_segment() -> None:
    p = _preview()
    suppress_stale_edges(p, [_cell("1Q", "home_team_total", 48)], NOW)
    q = p["segments"]["1Q"]
    assert q["home_team_total_fire_rating"] is None and q["home_team_total_edge_pts"] is None
    assert q["fire_rating"] == 5  # headline is spread/total driven
    assert p["home_team_total_fire_rating"] == 4
