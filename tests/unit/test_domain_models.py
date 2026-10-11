from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import (
    AvailabilityStatus,
    CanonicalGame,
    DecisionStatus,
    GameStatus,
    MarketState,
    complete_market_states,
)


def _game(**overrides: object) -> CanonicalGame:
    values: dict[str, object] = {
        "game_id": "game-1",
        "season": 2026,
        "season_type": "REG",
        "week": 1,
        "scheduled_start_utc": datetime(2026, 9, 11, tzinfo=UTC),
        "home_team_id": "PHI",
        "away_team_id": "DAL",
        "status": GameStatus.SCHEDULED,
        "created_at_utc": datetime(2026, 8, 14, tzinfo=UTC),
        "updated_at_utc": datetime(2026, 8, 14, tzinfo=UTC),
    }
    values.update(overrides)
    return CanonicalGame.model_validate(values)


def test_game_requires_nfl_distinct_teams_and_utc() -> None:
    assert _game().league == "NFL"
    with pytest.raises(ValidationError, match="league must be NFL"):
        _game(league="NCAAF")
    with pytest.raises(ValidationError, match="must differ"):
        _game(away_team_id="PHI")
    with pytest.raises(ValidationError, match="timezone info"):
        _game(scheduled_start_utc=datetime(2026, 9, 11))
    eastern = timezone(-timedelta(hours=4))
    with pytest.raises(ValidationError, match="must be UTC-aware"):
        _game(scheduled_start_utc=datetime(2026, 9, 10, 20, tzinfo=eastern))


def test_unavailable_state_requires_reason_provenance_and_matching_decision() -> None:
    base = {
        "game_id": "game-1",
        "segment": Segment.FULL_GAME,
        "market": Market.MONEYLINE,
        "availability": AvailabilityStatus.UNAVAILABLE,
        "decision": DecisionStatus.UNAVAILABLE,
    }
    with pytest.raises(ValidationError, match="reason and provenance"):
        MarketState.model_validate(base)
    with pytest.raises(ValidationError, match="UNAVAILABLE decision"):
        MarketState.model_validate(
            {**base, "decision": DecisionStatus.PASS, "reason": "absent", "provenance": ["p"]}
        )


def test_complete_states_reject_cross_game_observation() -> None:
    observed = MarketState(
        game_id="other-game",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        availability=AvailabilityStatus.AVAILABLE,
        decision=DecisionStatus.PASS,
    )
    with pytest.raises(ValueError, match="different game"):
        complete_market_states(
            "game-1",
            {(Segment.FULL_GAME, Market.MONEYLINE): observed},
            unavailable_reason="not quoted",
            provenance=("probe",),
        )


def test_historical_replay_availability_uses_snapshot_timestamp() -> None:
    """Test that historical data uses available_at_utc (snapshot time) for leakage guard."""
    from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
    
    kickoff = datetime(2026, 9, 11, 17, 0, tzinfo=UTC)
    
    snapshot_t_minus_10m = datetime(2026, 9, 11, 16, 50, tzinfo=UTC)
    ingested_much_later = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    
    historical_obs = OddsObservation(
        observation_id="hist-1",
        game_id="game-1",
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker="draftkings",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side="PHI",
        line=-3.0,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=0.524,
        provider_timestamp_utc=snapshot_t_minus_10m,
        ingested_at_utc=ingested_much_later,
        is_live=False,
        raw_payload_ref="raw/2026-09-11/snapshot.json",
        source="odds_api_historical",
        available_at_utc=snapshot_t_minus_10m,
    )
    
    decision_after_snapshot = datetime(2026, 9, 11, 16, 55, tzinfo=UTC)
    assert is_pre_event_available(
        historical_obs, as_of_utc=decision_after_snapshot, kickoff_utc=kickoff
    ), "T-10m snapshot should be available for decision at T-5m"
    
    decision_before_snapshot = datetime(2026, 9, 11, 16, 45, tzinfo=UTC)
    assert not is_pre_event_available(
        historical_obs, as_of_utc=decision_before_snapshot, kickoff_utc=kickoff
    ), "T-10m snapshot should NOT be available for decision at T-15m (before snapshot)"


def test_available_at_only_trusted_for_historical_source() -> None:
    from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available

    kickoff = datetime(2026, 9, 11, 17, 0, tzinfo=UTC)
    early = datetime(2026, 9, 11, 16, 50, tzinfo=UTC)
    live_obs = OddsObservation(
        observation_id="live-1",
        game_id="game-1",
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker="draftkings",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side="PHI",
        line=-3.0,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=0.524,
        provider_timestamp_utc=early,
        ingested_at_utc=datetime(2026, 10, 1, tzinfo=UTC),
        is_live=False,
        raw_payload_ref="raw/live.json",
        available_at_utc=early,
    )
    assert not is_pre_event_available(
        live_obs, as_of_utc=datetime(2026, 9, 11, 16, 55, tzinfo=UTC), kickoff_utc=kickoff
    )
