"""Tests for market signal features with strict leakage prevention."""

from datetime import UTC, datetime, timedelta

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, UtcDatetime
from gbsv_nfl.features.market_signals import (
    extract_market_signals,
)


@pytest.fixture
def kickoff_utc() -> datetime:
    """Fixed kickoff time for testing."""
    return datetime(2026, 10, 11, 20, 0, tzinfo=UTC)


@pytest.fixture
def sample_observations(kickoff_utc: datetime) -> list[OddsObservation]:
    """Sample observations for a spread market."""
    base_time = kickoff_utc - timedelta(hours=2)
    
    return [
        # Pinnacle (sharp) opening at -3.0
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
            provider_timestamp_utc=base_time,
            ingested_at_utc=base_time,
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # DraftKings (square) opening at -3.0
        OddsObservation(
            observation_id="obs2",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time,
            ingested_at_utc=base_time,
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # Pinnacle moves to -3.5 (sharp movement)
        OddsObservation(
            observation_id="obs3",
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
            provider_timestamp_utc=base_time + timedelta(minutes=30),
            ingested_at_utc=base_time + timedelta(minutes=30),
            is_live=False,
            raw_payload_ref="ref2",
            source_quality_flags=(),
        ),
        # FanDuel (square) stays at -3.0 (slower to react)
        OddsObservation(
            observation_id="obs4",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="fanduel",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time + timedelta(minutes=30),
            ingested_at_utc=base_time + timedelta(minutes=30),
            is_live=False,
            raw_payload_ref="ref2",
            source_quality_flags=(),
        ),
        # DraftKings moves to -3.5 (following sharp)
        OddsObservation(
            observation_id="obs5",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time + timedelta(minutes=45),
            ingested_at_utc=base_time + timedelta(minutes=45),
            is_live=False,
            raw_payload_ref="ref3",
            source_quality_flags=(),
        ),
        # FanDuel moves to -3.5
        OddsObservation(
            observation_id="obs6",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="fanduel",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time + timedelta(minutes=50),
            ingested_at_utc=base_time + timedelta(minutes=50),
            is_live=False,
            raw_payload_ref="ref4",
            source_quality_flags=(),
        ),
    ]


def test_leakage_prevention_rejects_as_of_after_kickoff(
    sample_observations: list[OddsObservation],
    kickoff_utc: datetime,
) -> None:
    """Strict leakage test: as_of_utc >= kickoff_utc must raise ValueError."""
    with pytest.raises(ValueError, match="Leakage"):
        extract_market_signals(
            sample_observations,
            game_id="game1",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            as_of_utc=kickoff_utc,  # Equal to kickoff
            kickoff_utc=kickoff_utc,
        )
    
    with pytest.raises(ValueError, match="Leakage"):
        extract_market_signals(
            sample_observations,
            game_id="game1",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            as_of_utc=kickoff_utc + timedelta(minutes=1),  # After kickoff
            kickoff_utc=kickoff_utc,
        )


def test_leakage_prevention_only_uses_observations_before_as_of(
    sample_observations: list[OddsObservation],
    kickoff_utc: datetime,
) -> None:
    """Strict leakage test: only observations with timestamp <= as_of_utc are used."""
    as_of = kickoff_utc - timedelta(minutes=90)  # 1.5 hours before kickoff
    
    signals = extract_market_signals(
        sample_observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff_utc,
    )
    
    # Should see observations up to and including as_of (18:30)
    # Pinnacle, DraftKings, and FanDuel all have observations by then
    assert len(signals.line_movements) == 3  # Pinnacle, DraftKings, FanDuel
    
    # Pinnacle should show movement from -3.0 to -3.5
    pinnacle_movement = next(
        lm for lm in signals.line_movements if lm.bookmaker == "pinnacle"
    )
    assert pinnacle_movement.open_line == -3.0
    assert pinnacle_movement.close_line == -3.5
    assert pinnacle_movement.line_movement == -0.5
    
    # DraftKings should show NO movement yet (still at open)
    dk_movement = next(
        lm for lm in signals.line_movements if lm.bookmaker == "draftkings"
    )
    assert dk_movement.open_line == -3.0
    assert dk_movement.close_line == -3.0
    assert dk_movement.line_movement == 0.0
    
    # FanDuel appears at as_of with no prior observations
    fd_movement = next(
        lm for lm in signals.line_movements if lm.bookmaker == "fanduel"
    )
    assert fd_movement.open_line == -3.0
    assert fd_movement.close_line == -3.0
    assert fd_movement.line_movement == 0.0


def test_line_movement_extraction(
    sample_observations: list[OddsObservation],
    kickoff_utc: datetime,
) -> None:
    """Test line movement extraction from open to close."""
    as_of = kickoff_utc - timedelta(minutes=1)  # Just before kickoff
    
    signals = extract_market_signals(
        sample_observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff_utc,
    )
    
    assert len(signals.line_movements) == 3  # Pinnacle, DraftKings, FanDuel
    
    # All should show movement from -3.0 to -3.5
    for lm in signals.line_movements:
        assert lm.open_line == -3.0
        assert lm.close_line == -3.5
        assert lm.line_movement == -0.5


def test_key_number_crossing_detection(kickoff_utc: datetime) -> None:
    """Test detection of key number crossings (3, 7, 10 for spreads)."""
    base_time = kickoff_utc - timedelta(hours=2)
    
    observations = [
        # Pinnacle crosses from -2.5 to -3.5 (crosses key number 3)
        OddsObservation(
            observation_id="obs1",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-2.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time,
            ingested_at_utc=base_time,
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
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
            provider_timestamp_utc=base_time + timedelta(minutes=30),
            ingested_at_utc=base_time + timedelta(minutes=30),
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
        as_of_utc=kickoff_utc - timedelta(minutes=1),
        kickoff_utc=kickoff_utc,
    )
    
    assert signals.key_number_crossings == 1
    assert len(signals.line_movements) == 1
    assert 3.0 in signals.line_movements[0].crossed_key_numbers


def test_sharp_square_gap_calculation(
    sample_observations: list[OddsObservation],
    kickoff_utc: datetime,
) -> None:
    """Test calculation of sharp-vs-square gap."""
    as_of = kickoff_utc - timedelta(minutes=1)
    
    signals = extract_market_signals(
        sample_observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=as_of,
        kickoff_utc=kickoff_utc,
    )
    
    # Should have gaps at different timestamps
    assert len(signals.sharp_square_gaps) > 0
    
    # At 30 minutes: Pinnacle at -3.5, DK/FD at -3.0
    # Gap should be -3.5 - (-3.0) = -0.5
    gap_30min = next(
        g for g in signals.sharp_square_gaps
        if "pinnacle" in g.sharp_bookmakers
        and g.square_line == -3.0
    )
    assert gap_30min.sharp_line == -3.5
    assert gap_30min.gap == -0.5
    assert gap_30min.sharp_moved_first is True  # Pinnacle moved first


def test_reverse_line_movement_detection(kickoff_utc: datetime) -> None:
    """Test RLM detection when sharp and square books diverge."""
    base_time = kickoff_utc - timedelta(hours=2)
    
    observations = [
        # Pinnacle (sharp) opens at -3.0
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
            provider_timestamp_utc=base_time,
            ingested_at_utc=base_time,
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # DraftKings (square) opens at -3.0
        OddsObservation(
            observation_id="obs2",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time,
            ingested_at_utc=base_time,
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # Pinnacle moves to -2.5 (sharps buying back on favorite)
        OddsObservation(
            observation_id="obs3",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-2.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time + timedelta(minutes=30),
            ingested_at_utc=base_time + timedelta(minutes=30),
            is_live=False,
            raw_payload_ref="ref2",
            source_quality_flags=(),
        ),
        # DraftKings moves to -3.5 (public betting favorite)
        OddsObservation(
            observation_id="obs4",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.5,
            american_price=-110,
            decimal_price=1.909,
            implied_probability_raw=0.524,
            provider_timestamp_utc=base_time + timedelta(minutes=30),
            ingested_at_utc=base_time + timedelta(minutes=30),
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
        as_of_utc=kickoff_utc - timedelta(minutes=1),
        kickoff_utc=kickoff_utc,
    )
    
    assert signals.reverse_line_movement is not None
    assert signals.reverse_line_movement.detected is True
    assert signals.reverse_line_movement.sharp_line == -2.5
    assert signals.reverse_line_movement.square_line == -3.5
    assert signals.reverse_line_movement.magnitude == 1.0  # Gap of 1.0


def test_steam_detection(kickoff_utc: datetime) -> None:
    """Test coordinated line movement (steam) detection across multiple books."""
    base_time = kickoff_utc - timedelta(hours=1)
    
    observations = []
    bookmakers = ["pinnacle", "draftkings", "fanduel", "betmgm"]
    
    # All books open at -3.0
    for i, bookmaker in enumerate(bookmakers):
        observations.append(
            OddsObservation(
                observation_id=f"obs_{i}_open",
                game_id="game1",
                provider="the_odds_api",
                provider_event_id="event1",
                bookmaker=bookmaker,
                segment=Segment.FULL_GAME,
                market=Market.SPREAD,
                side="Home",
                line=-3.0,
                american_price=-110,
                decimal_price=1.909,
                implied_probability_raw=0.524,
                provider_timestamp_utc=base_time,
                ingested_at_utc=base_time,
                is_live=False,
                raw_payload_ref="ref1",
                source_quality_flags=(),
            )
        )
    
    # All books move to -3.5 within 10 minutes (steam move)
    for i, bookmaker in enumerate(bookmakers):
        observations.append(
            OddsObservation(
                observation_id=f"obs_{i}_steam",
                game_id="game1",
                provider="the_odds_api",
                provider_event_id="event1",
                bookmaker=bookmaker,
                segment=Segment.FULL_GAME,
                market=Market.SPREAD,
                side="Home",
                line=-3.5,
                american_price=-110,
                decimal_price=1.909,
                implied_probability_raw=0.524,
                provider_timestamp_utc=base_time + timedelta(minutes=5 + i),
                ingested_at_utc=base_time + timedelta(minutes=5 + i),
                is_live=False,
                raw_payload_ref="ref2",
                source_quality_flags=(),
            )
        )
    
    signals = extract_market_signals(
        observations,
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=kickoff_utc - timedelta(minutes=1),
        kickoff_utc=kickoff_utc,
        steam_window_minutes=15.0,
        min_steam_bookmakers=3,
    )
    
    # Should detect steam move (4 bookmakers moving within 15 minutes)
    assert len(signals.steam_moves) > 0
    steam = signals.steam_moves[0]
    assert len(steam.bookmakers) >= 3
    assert steam.direction == "down"  # Line moved down (more negative)
    assert steam.magnitude == pytest.approx(0.5, abs=0.1)


def test_vig_shift_detection(kickoff_utc: datetime) -> None:
    """Test juice/vig shift detection without line change."""
    base_time = kickoff_utc - timedelta(hours=2)
    
    observations = [
        # Pinnacle at -3.0 with -110 juice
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
            provider_timestamp_utc=base_time,
            ingested_at_utc=base_time,
            is_live=False,
            raw_payload_ref="ref1",
            source_quality_flags=(),
        ),
        # Pinnacle at -3.0 with -115 juice (vig shift)
        OddsObservation(
            observation_id="obs2",
            game_id="game1",
            provider="the_odds_api",
            provider_event_id="event1",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Home",
            line=-3.0,
            american_price=-115,
            decimal_price=1.870,
            implied_probability_raw=0.535,
            provider_timestamp_utc=base_time + timedelta(minutes=30),
            ingested_at_utc=base_time + timedelta(minutes=30),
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
        as_of_utc=kickoff_utc - timedelta(minutes=1),
        kickoff_utc=kickoff_utc,
    )
    
    assert len(signals.vig_shifts) == 1
    shift = signals.vig_shifts[0]
    assert shift.bookmaker == "pinnacle"
    assert shift.line == -3.0
    assert shift.open_american_price == -110
    assert shift.close_american_price == -115
    assert shift.vig_shift_cents == -5


def test_empty_signals_when_no_observations(kickoff_utc: datetime) -> None:
    """Test that empty signals are returned when no observations available."""
    signals = extract_market_signals(
        [],
        game_id="game1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        as_of_utc=kickoff_utc - timedelta(hours=1),
        kickoff_utc=kickoff_utc,
    )
    
    assert signals.total_bookmakers == 0
    assert len(signals.line_movements) == 0
    assert len(signals.vig_shifts) == 0
    assert len(signals.steam_moves) == 0
    assert len(signals.sharp_square_gaps) == 0
    assert signals.reverse_line_movement is None
