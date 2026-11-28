"""Emit exactly 15 explicit cells per game from stored observations."""

from collections.abc import Sequence
from datetime import UTC, datetime

from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.domain.models import (
    AvailabilityStatus,
    CanonicalGame,
    DecisionStatus,
    MarketState,
    OddsObservation,
    complete_market_states,
    is_pre_event_available,
)


def build_game_cells(
    game: CanonicalGame,
    observations: Sequence[OddsObservation],
    *,
    as_of_utc: datetime | None = None,
    unavailable_reason: str = "no direct sportsbook quote at or before as-of",
) -> tuple[MarketState, ...]:
    as_of = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    valid = [
        observation
        for observation in observations
        if observation.game_id == game.game_id
        and is_pre_event_available(
            observation,
            as_of_utc=as_of,
            kickoff_utc=game.scheduled_start_utc,
        )
    ]
    observed: dict[tuple[Segment, Market], MarketState] = {}
    for cell in EXPECTED_CELLS:
        quotes = [
            observation
            for observation in valid
            if observation.segment is cell.segment and observation.market is cell.market
        ]
        if not quotes:
            continue
        latest = max(quotes, key=lambda item: item.provider_timestamp_utc)
        observed[(cell.segment, cell.market)] = MarketState(
            game_id=game.game_id,
            segment=cell.segment,
            market=cell.market,
            availability=AvailabilityStatus.AVAILABLE,
            decision=DecisionStatus.PASS,
            provider=latest.provider,
            bookmaker=latest.bookmaker,
            reason="quoted; no bet policy applied",
            provenance=(latest.raw_payload_ref, latest.observation_id),
        )
    return complete_market_states(
        game.game_id,
        observed,
        unavailable_reason=unavailable_reason,
        provenance=("observation_store", "complete_market_states"),
    )
