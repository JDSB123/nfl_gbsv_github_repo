"""Tests for historical CLI backfill planning and quota estimation."""

from gbsv_nfl.providers.the_odds_api import FEATURED_MARKET_KEYS


def test_featured_markets_are_sport_level_compatible() -> None:
    """Sport-level historical endpoint only accepts h2h, spreads, totals.
    
    Team totals require per-event endpoint and force 422 errors on sport-level.
    This test ensures FEATURED_MARKET_KEYS matches the sport-level contract.
    """
    assert FEATURED_MARKET_KEYS == ("h2h", "spreads", "totals")
    assert "team_totals" not in FEATURED_MARKET_KEYS
