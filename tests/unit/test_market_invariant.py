from gbsv_nfl.domain.markets import (
    EXPECTED_CELLS,
    EXPECTED_CELLS_PER_GAME,
    MARKETS,
    SEGMENTS,
    Market,
    Segment,
)
from gbsv_nfl.domain.models import AvailabilityStatus, complete_market_states


def test_immutable_scope_is_exactly_fifteen_unique_cells() -> None:
    assert SEGMENTS == (Segment.FIRST_QUARTER, Segment.FIRST_HALF, Segment.FULL_GAME)
    assert len(MARKETS) == 5
    assert set(MARKETS) == set(Market)
    assert len(EXPECTED_CELLS) == EXPECTED_CELLS_PER_GAME == 15
    assert len(set(EXPECTED_CELLS)) == 15


def test_complete_output_emits_all_unavailable_states_with_provenance() -> None:
    states = complete_market_states(
        "nfl-game-1",
        {},
        unavailable_reason="provider returned no direct quote",
        provenance=("the_odds_api:event-1:2026-08-14T00:00:00Z",),
    )
    assert len(states) == 15
    assert all(state.availability is AvailabilityStatus.UNAVAILABLE for state in states)
    assert all(state.reason and state.provenance for state in states)
