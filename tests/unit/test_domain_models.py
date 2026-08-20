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
