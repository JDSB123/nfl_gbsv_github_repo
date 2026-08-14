"""Explicit segment-market coverage summaries."""

from collections import Counter
from dataclasses import dataclass

from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.domain.models import OddsObservation


@dataclass(frozen=True, slots=True)
class CoverageRow:
    segment: Segment
    market: Market
    games_with_quote: int


def coverage_by_cell(observations: tuple[OddsObservation, ...]) -> tuple[CoverageRow, ...]:
    quoted_games = Counter(
        (observation.segment, observation.market, observation.game_id)
        for observation in observations
    )
    totals = Counter((segment, market) for segment, market, _ in quoted_games)
    return tuple(
        CoverageRow(cell.segment, cell.market, totals[(cell.segment, cell.market)])
        for cell in EXPECTED_CELLS
    )
