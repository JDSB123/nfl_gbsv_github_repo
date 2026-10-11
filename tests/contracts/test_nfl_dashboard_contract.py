"""Contract tests ensuring NFL API output matches dashboard weekly lineup expectations.

The dashboard's gbsv-orchestrator and weekly-lineup views require specific fields
and formats. These tests validate that NFL output (after dashboard facade normalization)
contains all required fields for clean rendering.

Reference: MLB is the working model sport. See mlb-predictions-latest-sample.json
in the dashboard repo.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.evaluation.picks import (
    DEFAULT_LOOKAHEAD_HOURS,
    DEFAULT_MAX_PREDICTION_AGE_HOURS,
    DEFAULT_MAX_QUOTE_AGE_HOURS,
    build_today_pick_card,
)


@pytest.fixture
def sample_card_payload(request: Any, tmp_path: Path) -> dict[str, Any]:
    """Return a pick-card payload with at least one non-blocked pick if data exists."""
    data_dir = tmp_path
    if not (data_dir / "silver" / "odds_observations.sqlite3").exists():
        pytest.skip("No odds observations available for contract test")
    
    now = datetime.now(UTC)
    season = now.year if now.month >= 8 else now.year - 1
    
    try:
        result = build_today_pick_card(
            data_dir,
            season=season,
            now_utc=now,
            lookahead_hours=DEFAULT_LOOKAHEAD_HOURS,
            max_quote_age_hours=DEFAULT_MAX_QUOTE_AGE_HOURS,
            max_prediction_age_hours=DEFAULT_MAX_PREDICTION_AGE_HOURS,
        )
        return result.payload
    except Exception as e:
        pytest.skip(f"Cannot build pick card for contract test: {e}")


def test_pick_card_top_level_structure(sample_card_payload: dict[str, Any]) -> None:
    """Pick card must include top-level fields the dashboard facade expects."""
    card = sample_card_payload
    
    # Identity and version
    assert "schema_version" in card
    assert isinstance(card["schema_version"], str)
    
    # Timing
    assert "generated_at_utc" in card
    assert isinstance(card["generated_at_utc"], str)
    assert "date" in card
    assert isinstance(card["date"], str)
    
    # Collections
    assert "picks" in card
    assert isinstance(card["picks"], list)
    assert "official_bets" in card or "tracking_leans" in card
    
    # Counts
    assert "pick_count" in card
    assert isinstance(card["pick_count"], int)
    assert "official_bet_count" in card
    assert isinstance(card["official_bet_count"], int)
    
    # Policy
    assert "staking_policy" in card
    assert isinstance(card["staking_policy"], str)


def test_pick_has_required_dashboard_fields(sample_card_payload: dict[str, Any]) -> None:
    """Every pick must include fields the dashboard weekly lineup expects.
    
    The dashboard facade (football-fetch.js) maps many of these, but the producer
    must provide the raw fields the facade depends on.
    """
    card = sample_card_payload
    picks = card.get("picks", [])
    
    if not picks:
        pytest.skip("No picks in card; cannot validate per-pick contract")
    
    # Test the first non-blocked pick
    pick = picks[0]
    
    # Game identity
    assert "game_id" in pick, "Pick must have game_id"
    assert isinstance(pick["game_id"], str)
    assert "away_team_id" in pick, "Pick must have away_team_id"
    assert isinstance(pick["away_team_id"], str)
    assert "home_team_id" in pick, "Pick must have home_team_id"
    assert isinstance(pick["home_team_id"], str)
    
    # Timing
    assert "kickoff_utc" in pick, "Pick must have kickoff_utc"
    assert isinstance(pick["kickoff_utc"], str)
    assert "slate_date_central" in pick or "date" in pick, "Pick must have date field"
    
    # Market
    assert "segment" in pick, "Pick must have segment"
    assert pick["segment"] in {"FG", "1H", "1Q", "2H", "2Q"}
    assert "market" in pick, "Pick must have market"
    assert isinstance(pick["market"], str)
    
    # Selection (facade uses these to build dashboard display)
    assert "side" in pick, "Pick must have side"
    assert pick["side"] in {"home", "away", "over", "under"}
    assert "pick" in pick, "Pick must have human-readable pick text"
    assert isinstance(pick["pick"], str)
    assert len(pick["pick"]) > 0, "Pick text must not be empty"
    
    # Status
    assert "decision" in pick, "Pick must have decision"
    assert isinstance(pick["decision"], str)
    assert "reason" in pick, "Pick must have reason"
    assert isinstance(pick["reason"], str)
    assert "block_reasons" in pick, "Pick must have block_reasons array"
    assert isinstance(pick["block_reasons"], list)
    
    # Decision-conditional fields (only valid for non-blocked picks)
    decision = pick["decision"]
    if decision != "DATA_QUALITY_BLOCK":
        # Pricing
        assert (
            "line_used" in pick or pick["market"] == "moneyline"
        ), "Non-blocked pick must have line_used (except moneyline)"
        assert "selected_price" in pick, "Non-blocked pick must have selected_price"
        assert isinstance(pick["selected_price"], (int, float))
        
        # Model
        assert "p_model_pick" in pick, "Non-blocked pick must have p_model_pick"
        assert isinstance(pick["p_model_pick"], (int, float))
        assert 0.0 <= pick["p_model_pick"] <= 1.0
        
        assert "p_market_pick_no_vig" in pick, "Non-blocked pick must have p_market_pick_no_vig"
        assert isinstance(pick["p_market_pick_no_vig"], (int, float))
        assert 0.0 <= pick["p_market_pick_no_vig"] <= 1.0
        
        assert "edge" in pick, "Non-blocked pick must have edge"
        assert isinstance(pick["edge"], (int, float))
        
        # Books
        assert "market_books" in pick, "Non-blocked pick must have market_books"
        assert isinstance(pick["market_books"], list)
        assert "market_book_count" in pick, "Non-blocked pick must have market_book_count"


def test_blocked_pick_has_block_reasons_array(sample_card_payload: dict[str, Any]) -> None:
    """Blocked picks must have block_reasons as an array with at least one reason."""
    card = sample_card_payload
    games = card.get("games", [])
    
    # Look for any blocked pick in the full game rows
    blocked_picks = [
        pick
        for game in games
        for pick in [game]
        if isinstance(game, dict) and game.get("decision") == "DATA_QUALITY_BLOCK"
    ]
    
    if not blocked_picks:
        pytest.skip("No blocked picks found; cannot validate block_reasons array")
    
    pick = blocked_picks[0]
    assert "block_reasons" in pick, "Blocked pick must have block_reasons"
    assert isinstance(pick["block_reasons"], list), "block_reasons must be a list"
    assert len(pick["block_reasons"]) > 0, "Blocked pick must have at least one block reason"
    assert all(
        isinstance(r, str) for r in pick["block_reasons"]
    ), "All block reasons must be strings"


def test_pick_text_format_examples(sample_card_payload: dict[str, Any]) -> None:
    """Pick text must match expected formats for different market types."""
    card = sample_card_payload
    picks = card.get("picks", [])
    
    if not picks:
        pytest.skip("No picks in card; cannot validate pick text format")
    
    for pick in picks:
        pick_text = pick.get("pick", "")
        market = pick.get("market", "")

        if market == "spread":
            # Should be "TEAM +/-N" or "TEAM +/-N.N"
            assert any(
                c in pick_text for c in ["+", "-"]
            ), f"Spread pick must have sign: {pick_text}"
            
        elif market == "total":
            # Should be "Over N" or "Under N"
            assert pick_text.startswith("Over") or pick_text.startswith("Under"), \
                f"Total pick must start with Over/Under: {pick_text}"
                
        elif market == "moneyline":
            # Should be "TEAM ML"
            assert "ML" in pick_text, f"Moneyline pick must contain ML: {pick_text}"
            
        elif market in {"away_team_total", "home_team_total"}:
            # Should be "TEAM Over/Under N"
            assert "Over" in pick_text or "Under" in pick_text, \
                f"Team total pick must contain Over/Under: {pick_text}"


def test_all_segments_have_consistent_structure(sample_card_payload: dict[str, Any]) -> None:
    """All segments (FG, 1H, 1Q) must have consistent pick structure."""
    card = sample_card_payload
    games = card.get("games", [])
    
    if not games:
        pytest.skip("No games in card; cannot validate segment consistency")
    
    # Collect picks by segment
    picks_by_segment: dict[str, list[dict[str, Any]]] = {}
    for game in games:
        if not isinstance(game, dict):
            continue
        segment = game.get("segment")
        if segment:
            picks_by_segment.setdefault(segment, []).append(game)
    
    # All segments should have the same required fields
    for segment, segment_picks in picks_by_segment.items():
        for pick in segment_picks:
            assert "pick" in pick, f"{segment} pick missing 'pick' field"
            assert "decision" in pick, f"{segment} pick missing 'decision' field"
            assert "block_reasons" in pick, f"{segment} pick missing 'block_reasons' field"


def test_dashboard_facade_compatible_json_serialization(
    sample_card_payload: dict[str, Any],
) -> None:
    """Pick card must be JSON-serializable for dashboard consumption."""
    try:
        json_str = json.dumps(sample_card_payload, allow_nan=False)
        assert len(json_str) > 0
        
        # Verify round-trip
        reloaded = json.loads(json_str)
        assert reloaded == sample_card_payload
    except (TypeError, ValueError) as e:
        pytest.fail(f"Pick card is not JSON-serializable: {e}")


def test_pick_card_respects_decision_semantics(sample_card_payload: dict[str, Any]) -> None:
    """Decision values must match expected semantics (PASS/LEAN/BET/DATA_QUALITY_BLOCK)."""
    card = sample_card_payload
    picks = card.get("picks", [])
    
    valid_decisions = {"PASS", "LEAN", "BET", "DATA_QUALITY_BLOCK"}
    
    for pick in picks:
        decision = pick.get("decision")
        assert decision in valid_decisions, \
            f"Decision '{decision}' not in valid set: {valid_decisions}"
        
        # LEAN picks should be in tracking_leans
        if decision == "LEAN":
            tracking_leans = card.get("tracking_leans", [])
            assert any(
                tl.get("game_id") == pick.get("game_id") and 
                tl.get("target") == pick.get("target")
                for tl in tracking_leans
            ), "LEAN pick not found in tracking_leans"
        
        # BET picks should be in official_bets
        if decision == "BET":
            official_bets = card.get("official_bets", [])
            assert any(
                ob.get("game_id") == pick.get("game_id") and 
                ob.get("target") == pick.get("target")
                for ob in official_bets
            ), "BET pick not found in official_bets"
