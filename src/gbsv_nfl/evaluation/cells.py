"""Emit exactly 15 explicit cells per game from stored observations."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from gbsv_nfl.canonical.clock import ensure_utc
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

# One freshness rule for every quote consumer (the pick card uses the same limit).
DEFAULT_MAX_QUOTE_AGE_HOURS = 8


def build_game_cells(
    game: CanonicalGame,
    observations: Sequence[OddsObservation],
    *,
    as_of_utc: datetime | None = None,
    unavailable_reason: str = "no direct sportsbook quote at or before as-of",
    max_quote_age_hours: float | None = DEFAULT_MAX_QUOTE_AGE_HOURS,
) -> tuple[MarketState, ...]:
    """Emit the 15 cells for ``game`` from quotes available at ``as_of_utc``.

    A cell is AVAILABLE only when its latest pre-event quote is at most
    ``max_quote_age_hours`` old relative to ``as_of``. An older quote makes the cell
    UNAVAILABLE with an explicit stale reason, keeping that quote's provider, book and
    provenance so it is never presented as current. ``None`` disables the age limit
    (historical replay over sparse snapshots). A naive ``as_of_utc`` is rejected.
    """
    if max_quote_age_hours is not None and max_quote_age_hours <= 0:
        raise ValueError("max_quote_age_hours must be positive")
    as_of = ensure_utc(as_of_utc, "as_of_utc") if as_of_utc is not None else datetime.now(UTC)
    max_age = None if max_quote_age_hours is None else timedelta(hours=max_quote_age_hours)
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
        age = as_of - latest.provider_timestamp_utc
        if max_age is not None and age > max_age:
            observed[(cell.segment, cell.market)] = MarketState(
                game_id=game.game_id,
                segment=cell.segment,
                market=cell.market,
                availability=AvailabilityStatus.UNAVAILABLE,
                decision=DecisionStatus.UNAVAILABLE,
                provider=latest.provider,
                bookmaker=latest.bookmaker,
                reason=(
                    f"stale quote: latest pre-event quote at "
                    f"{latest.provider_timestamp_utc.isoformat()} is "
                    f"{age.total_seconds() / 3600:.1f}h old (limit {max_quote_age_hours:g}h)"
                ),
                provenance=(latest.raw_payload_ref, latest.observation_id),
            )
            continue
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
