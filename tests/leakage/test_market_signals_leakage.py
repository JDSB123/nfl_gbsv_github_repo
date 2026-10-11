"""Strict leakage tests for market signal features.

Ensures that market signal features respect point-in-time constraints:
- Feature as_of_utc must be < prediction time
- Feature as_of_utc must be < kickoff_utc
- Only observations with timestamp <= as_of_utc are used
"""

from datetime import UTC, datetime, timedelta

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, UtcDatetime
from gbsv_nfl.features.market_signals import extract_market_signals


def test_leakage_as_of_equals_kickoff_rejected() -> None:
    """as_of_utc == kickoff_utc must be rejected."""
    kickoff = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)
    
    with pytest.raises(ValueError, match="Leakage"):
        extract_market_signals(
            [],
            game_id="game1",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            as_of_utc=kickoff,
            kickoff_utc=kickoff,
        )


def test_leakage_as_of_after_kickoff_rejected() -> None:
    """as_of_utc > kickoff_utc must be rejected."""
    kickoff = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)
    
    with pytest.raises(ValueError, match="Leakage"):
        extract_market_signals(
            [],
            game_id="game1",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            as_of_utc=kickoff + timedelta(seconds=1),
            kickoff_utc=kickoff,
        )
    
    with pytest.raises(ValueError, match="Leakage"):
        extract_market_signals(
            [],
            game_id="game1",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            as_of_utc=kickoff + timedelta(hours=1),
            kickoff_utc=kickoff,
        )


def test_leakage_future_observations_excluded() -> None:
    """Observations with timestamp > as_of_utc must not be used."""
    kickoff = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)
    as_of = kickoff - timedelta(hours=1)
    
    observations = [
        # Observation before as_of (should be included)
        OddsObservation(
            observation_id="obs1",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=as_of - timedelta(minutes=30),
            ingested_at_utc=as_of - timedelta(minutes=30),
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # Observation after as_of (should NOT be included)
        OddsObservation(
            observation_id="obs2",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=as_of + timedelta(minutes=10),
            ingested_at_utc=as_of + timedelta(minutes=10),
            is_live=False,
            raw_payload_ref="ref2",
            source_quality_flags=(),
        ),
        # Observation way after as_of (should NOT be included)
        OddsObservation(
            observation_id="obs3",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-4.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=kickoff - timedelta(minutes=5),
            ingested_at_utc=kickoff - timedelta(minutes=5),
            is_live=False,
            raw_payload_ref="ref3",
            source_quality_flags=(),
        ),
    ]
    
    signals = extract_market_signals(
        observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff,
    )
    
    # Should only see 1 line movement (no movement, just open)
    assert len(signals.line_movements) == 1
    lm = signals.line_movements[0]
    
    # Open and close should both be -3.0 (the only observation before as_of)
    assert lm.open_line == -3.0
    assert lm.close_line == -3.0
    assert lm.line_movement == 0.0
    
    # Future lines (-3.5, -4.0) should NOT appear
    assert lm.close_line != -3.5
    assert lm.close_line != -4.0


def test_leakage_prediction_time_constraint() -> None:
    """In practice, as_of_utc < prediction_time < kickoff_utc.
    
    This test verifies the intended usage pattern where features are
    calculated at as_of_utc, predictions are made at prediction_time,
    and the game starts at kickoff_utc.
    """
    kickoff = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)
    prediction_time = kickoff - timedelta(minutes=30)
    as_of = prediction_time - timedelta(minutes=1)  # Features must be before prediction
    
    observations = [
        OddsObservation(
            observation_id="obs1",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=as_of - timedelta(hours=1),
            ingested_at_utc=as_of - timedelta(hours=1),
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
    ]
    
    # This should work: as_of < prediction_time < kickoff
    signals = extract_market_signals(
        observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff,
    )
    
    assert signals.as_of_utc < prediction_time < signals.kickoff_utc


def test_leakage_same_game_different_segments_isolated() -> None:
    """Market signals for different segments must use only relevant observations."""
    kickoff = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)
    as_of = kickoff - timedelta(hours=1)
    
    observations = [
        # Full game spread
        OddsObservation(
            observation_id="obs1",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=as_of - timedelta(minutes=30),
            ingested_at_utc=as_of - timedelta(minutes=30),
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # First half spread
        OddsObservation(
            observation_id="obs2",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FIRST_HALF,
            market=Market.SPREAD,
            side="Home",
            line=-1.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=as_of - timedelta(minutes=30),
            ingested_at_utc=as_of - timedelta(minutes=30),
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
    ]
    
    # Extract FG signals
    fg_signals = extract_market_signals(
        observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff,
    )
    
    # Should only see FG line (-3.0), not 1H line (-1.5)
    assert len(fg_signals.line_movements) == 1
    assert fg_signals.line_movements[0].open_line == -3.0
    
    # Extract 1H signals
    h1_signals = extract_market_signals(
        observations,
        game_id="game1",
        segment=Segment.FIRST_HALF,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff,
    )
    
    # Should only see 1H line (-1.5), not FG line (-3.0)
    assert len(h1_signals.line_movements) == 1
    assert h1_signals.line_movements[0].open_line == -1.5


def test_leakage_as_of_at_boundary_exactly() -> None:
    """as_of_utc <= observation_timestamp is the boundary (inclusive)."""
    kickoff = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)
    as_of = kickoff - timedelta(hours=1)
    
    observations = [
        # Observation exactly at as_of (should be included)
        OddsObservation(
            observation_id="obs1",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=as_of,
            ingested_at_utc=as_of,
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # Observation 1 second after as_of (should NOT be included)
        OddsObservation(
            observation_id="obs2",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=as_of + timedelta(seconds=1),
            ingested_at_utc=as_of + timedelta(seconds=1),
            is_live=False,
            raw_payload_ref="ref2",
            source_quality_flags=(),
        ),
    ]
    
    signals = extract_market_signals(
        observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff,
    )
    
    # Should see exactly 1 observation (the one at as_of)
    assert len(signals.line_movements) == 1
    assert signals.line_movements[0].close_line == -3.0  # Not -3.5
