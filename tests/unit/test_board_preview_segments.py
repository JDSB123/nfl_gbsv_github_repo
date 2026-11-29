from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.pipeline.board_preview_segments import build_preview_segments

NOW = datetime(2026, 10, 14, 20, 0, tzinfo=UTC)
KICK = NOW + timedelta(days=4)
GAME = {"game_id": "g1", "home_team_id": "GB", "away_team_id": "CHI"}


@pytest.fixture
def open_segment_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise 1H/1Q edge mechanics as if a segment model had passed its gate."""
    import gbsv_nfl.pipeline.board_preview_segments as bps

    monkeypatch.setattr(bps, "GATED_SEGMENTS", frozenset())


def _obs(
    book: str, seg: Segment, mkt: Market, side: str, line: float | None, price: int, i: int
) -> OddsObservation:
    dec = 1 + (price / 100 if price > 0 else 100 / -price)
    return OddsObservation(
        observation_id=f"o{i}",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="e",
        bookmaker=book,
        segment=seg,
        market=mkt,
        side=side,
        line=line,
        american_price=price,
        decimal_price=dec,
        implied_probability_raw=1 / dec,
        provider_timestamp_utc=NOW - timedelta(minutes=5),
        ingested_at_utc=NOW - timedelta(minutes=4),
        is_live=False,
        raw_payload_ref="r",
        available_at_utc=NOW - timedelta(minutes=4),
    )


@pytest.mark.usefixtures("open_segment_gates")
def test_segments_filled_two_way_no_vig_and_pass() -> None:
    obs = [
        _obs("pinnacle", Segment.FIRST_HALF, Market.SPREAD, "Green Bay Packers", -1.5, -110, 1),
        _obs("pinnacle", Segment.FIRST_HALF, Market.SPREAD, "Chicago Bears", 1.5, -110, 2),
        _obs("draftkings", Segment.FIRST_QUARTER, Market.TOTAL, "Over", 9.5, -120, 3),
        _obs("draftkings", Segment.FIRST_QUARTER, Market.TOTAL, "Under", 9.5, 100, 4),
    ]
    cells = [
        {
            "segment": "FG",
            "market": "moneyline",
            "american_price": -150,
            "line": None,
            "bookmaker": "fanduel",
            "availability": "AVAILABLE",
        }
    ]
    pred = {"ensemble": {"home_points": 24.0, "away_points": 20.0}}
    out = build_preview_segments(GAME, cells, pred, obs, NOW, KICK)
    sp = out["1h"]["spread"]
    assert sp["market_home_spread"] == -1.5 and sp["market_home_cover_prob"] == 0.5
    assert sp["market_probability_method"] == "two_way_no_vig_displayed_book"
    assert 0 < sp["home_cover_prob"] < 1 and sp["best_edge_side"] in {"home_cover", "away_cover"}
    assert sp["staking_policy"] == "PASS_GATE_NOT_MET" and 1 <= sp["fire_rating"] <= 5
    tot = out["1q"]["total"]
    assert tot["market_total"] == 9.5 and tot["over_prob"] is not None
    assert abs(tot["market_over_prob"] + tot["market_under_prob"] - 1) < 1e-6
    ml = out["fg"]["moneyline"]
    assert ml["market_probability_method"] == "one_sided_quote" and ml["home_ml_edge_prob"] is None
    assert out["1q"]["home_team_total"]["market_total"] is None
    assert out["1q"]["home_team_total"]["best_edge_prob"] is None
    assert set(out) == {"1h", "1q", "fg"}


def test_no_prediction_still_fills_market() -> None:
    cells = [
        {
            "segment": "1H",
            "market": "total",
            "american_price": -110,
            "line": 20.5,
            "bookmaker": "pinnacle",
            "availability": "AVAILABLE",
        }
    ]
    out = build_preview_segments(GAME, cells, None, [], NOW, KICK)
    t = out["1h"]["total"]
    assert t["market_total"] == 20.5 and t["over_prob"] is None and t["fire_rating"] == 1


@pytest.mark.usefixtures("open_segment_gates")
def test_dashboard_shape() -> None:
    from gbsv_nfl.pipeline.board_preview_segments import attach_dashboard_preview

    obs = [
        _obs("pinnacle", Segment.FIRST_HALF, Market.TOTAL, "Over", 20.5, -110, 1),
        _obs("pinnacle", Segment.FIRST_HALF, Market.TOTAL, "Under", 20.5, -110, 2),
        _obs(
            "fanduel",
            Segment.FULL_GAME,
            Market.HOME_TEAM_TOTAL,
            "Green Bay Packers:Over",
            23.5,
            -115,
            3,
        ),
        _obs(
            "fanduel",
            Segment.FULL_GAME,
            Market.HOME_TEAM_TOTAL,
            "Green Bay Packers:Under",
            23.5,
            -105,
            4,
        ),
    ]
    pred = {"ensemble": {"home_points": 24.0, "away_points": 20.0}}
    segs = build_preview_segments(GAME, [], pred, obs, NOW, KICK)
    preview: dict[str, object] = {"status": "preview"}
    attach_dashboard_preview(preview, segs)
    assert preview["home_team_total_line"] == 23.5
    assert preview["home_team_total_over_prob"] is not None
    assert preview["home_team_total_over_edge_prob"] is not None
    assert isinstance(preview["home_team_total_fire_rating"], int)
    assert preview["away_team_total_over_prob"] is None
    seg = preview["segments"]
    assert isinstance(seg, dict) and set(seg) == {"1H", "1Q"}
    h1 = seg["1H"]
    assert h1["market_total"] == 20.5 and h1["over_prob"] is not None
    assert h1["best_edge_side"] in {"over", "under"} and h1["staking_policy"] == "PASS_GATE_NOT_MET"
    assert "away_team_total_fire_rating" in h1


@pytest.mark.usefixtures("open_segment_gates")
@pytest.mark.usefixtures("shrunk_calibration")
def test_segment_fire_thresholds_and_calibration() -> None:
    from gbsv_nfl.pipeline.board_preview_segments import calibrate, segment_fire_rating

    assert segment_fire_rating("1h", "spread", 0.06) == 3  # low-skill cap
    assert segment_fire_rating("1h", "total", 0.2) == 5
    # FG team-total slope shrunk to 0 (ADR_CALIBRATION_SHRINK): no thresholds, fire 1.
    assert segment_fire_rating("fg", "home_team_total", 0.5) == 1
    assert segment_fire_rating("1h", "spread", 0.0) == 1
    assert segment_fire_rating("1q", "home_team_total", 0.5) == 1  # no-skill market
    assert segment_fire_rating("fg", "moneyline", None) == 1
    # raw 1Q total over-skew is pulled back toward the realised rate
    assert calibrate("1q", "total", 0.6) < 0.55


def test_segment_ml_follows_segment_margin_and_team_totals_sum() -> None:
    from gbsv_nfl.pipeline.board_preview_segments import _block

    # Home projected +4 in the 1H; market has home -385 / away +317.
    mkt = {
        "line": None,
        "price_a": -385,
        "price_b": 317,
        "prob_a": 0.768,
        "bookmaker": "pinnacle",
        "books": ["pinnacle"],
        "method": "two_way_no_vig_displayed_book",
    }
    b = _block("1h", "moneyline", [], mkt, 14.0, 10.0)
    assert b["home_win_prob"] > 0.6
    assert b["best_edge_side"] != "away_ml"  # no dog ML against the projected segment leader
    tt = {
        "line": 27.5,
        "price_a": -110,
        "price_b": -110,
        "prob_a": 0.5,
        "bookmaker": "pinnacle",
        "books": ["pinnacle"],
        "method": "two_way_no_vig_displayed_book",
    }
    h = _block("fg", "home_team_total", [], tt, 27.0, 21.0)
    assert h["predicted_team_score"] == 27.0


def test_first_half_and_quarter_edges_withheld_without_gate() -> None:
    from gbsv_nfl.pipeline import board_preview_segments as bps

    for seg in ("1h", "1q"):
        for name in ("spread", "total", "moneyline", "home_team_total"):
            assert bps.segment_edge_gated(seg, name)
            assert bps.segment_fire_rating(seg, name, 0.5) == 1
    assert not bps.segment_edge_gated("fg", "moneyline")
    block = bps._block(
        "1h",
        "spread",
        [],
        {
            "line": -1.5,
            "price_a": -110,
            "price_b": -110,
            "prob_a": 0.5,
            "bookmaker": "b",
            "books": ["b"],
            "method": "m",
        },
        14.0,
        10.0,
    )
    assert block["best_edge_side"] is None and block["fire_rating"] == 1
    assert block["home_cover_edge_prob"] is None and block["spread_edge_pts"] is None
    assert block["edge_status"] == "NO_VALIDATED_SKILL"
    assert block["home_cover_prob"] is not None  # projection still shown


def test_direct_segment_scores_shown_labelled_and_gated() -> None:
    from gbsv_nfl.models.segment_scores import SCORE_LABEL, SEGMENT_SCORE_MODEL_ID
    from gbsv_nfl.pipeline.board_preview_segments import (
        SEGMENT_EDGE_GATE_PASSED,
        attach_dashboard_preview,
    )

    obs = [
        _obs("pinnacle", Segment.FIRST_HALF, Market.SPREAD, "Green Bay Packers", -1.5, -110, 1),
        _obs("pinnacle", Segment.FIRST_HALF, Market.SPREAD, "Chicago Bears", 1.5, -110, 2),
    ]
    pred = {"ensemble": {"home_margin": 3.0, "total": 44.0}}
    segs = build_preview_segments(
        GAME, [], pred, obs, NOW, KICK, {"1h": (13.25, 9.5), "1q": (4.0, 3.25)}
    )
    preview: dict[str, Any] = {}
    attach_dashboard_preview(preview, segs)
    assert not SEGMENT_EDGE_GATE_PASSED
    h1, q1 = preview["segments"]["1H"], preview["segments"]["1Q"]
    assert (h1["predicted_home_score"], h1["predicted_away_score"]) == (13.25, 9.5)
    assert (q1["predicted_home_score"], q1["predicted_away_score"]) == (4.0, 3.25)
    for row in (h1, q1):
        assert row["model_id"] == SEGMENT_SCORE_MODEL_ID
        assert row["score_label"] == SCORE_LABEL
        assert row["fire_rating"] == 1 and row["best_edge_side"] is None
        assert row["spread_edge_pts"] is None
    assert h1["market_home_spread"] == -1.5  # line still shown for reference
    assert "score_label" not in segs["fg"]["moneyline"]
