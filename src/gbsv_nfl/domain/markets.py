"""Single source of truth for the immutable NFL segment-market scope."""

from dataclasses import dataclass
from enum import StrEnum
from itertools import product


class Segment(StrEnum):
    FIRST_QUARTER = "1Q"
    FIRST_HALF = "1H"
    FULL_GAME = "FG"


class Market(StrEnum):
    SPREAD = "spread"
    TOTAL = "total"
    MONEYLINE = "moneyline"
    AWAY_TEAM_TOTAL = "away_team_total"
    HOME_TEAM_TOTAL = "home_team_total"


SEGMENTS: tuple[Segment, ...] = tuple(Segment)
MARKETS: tuple[Market, ...] = tuple(Market)
EXPECTED_CELLS_PER_GAME = 15


@dataclass(frozen=True, slots=True)
class SegmentMarketCell:
    segment: Segment
    market: Market


EXPECTED_CELLS: tuple[SegmentMarketCell, ...] = tuple(
    SegmentMarketCell(segment, market) for segment, market in product(SEGMENTS, MARKETS)
)

if len(EXPECTED_CELLS) != EXPECTED_CELLS_PER_GAME or len(set(EXPECTED_CELLS)) != len(
    EXPECTED_CELLS
):
    raise RuntimeError("The immutable 15-cell NFL scope is internally inconsistent")
