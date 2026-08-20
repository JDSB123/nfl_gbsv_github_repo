"""Explicit segment-market coverage summaries."""

from collections import Counter
from dataclasses import dataclass
from datetime import date

from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.domain.models import OddsObservation


@dataclass(frozen=True, slots=True)
class CoverageRow:
    segment: Segment
    market: Market
    games_with_quote: int


@dataclass(frozen=True, slots=True)
class EventBookCoverageRow:
    segment: Segment
    market: Market
    quote_count: int


@dataclass(frozen=True, slots=True)
class EventBookCoverageReport:
    game_id: str
    provider: str
    bookmaker: str
    provider_timestamp_date: date
    quoted_cell_count: int
    rows: tuple[EventBookCoverageRow, ...]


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


def coverage_by_event_book_date(
    observations: tuple[OddsObservation, ...],
) -> tuple[EventBookCoverageReport, ...]:
    """Return all 15 cells for every observed event, provider, book, and UTC date."""
    grouped: dict[tuple[str, str, str, date], Counter[tuple[Segment, Market]]] = {}
    for observation in observations:
        key = (
            observation.game_id,
            observation.provider,
            observation.bookmaker,
            observation.provider_timestamp_utc.date(),
        )
        grouped.setdefault(key, Counter())[(observation.segment, observation.market)] += 1
    return tuple(
        EventBookCoverageReport(
            game_id=game_id,
            provider=provider,
            bookmaker=bookmaker,
            provider_timestamp_date=provider_timestamp_date,
            quoted_cell_count=sum(
                count > 0 for count in counts.values()
            ),
            rows=tuple(
                EventBookCoverageRow(
                    segment=cell.segment,
                    market=cell.market,
                    quote_count=counts[(cell.segment, cell.market)],
                )
                for cell in EXPECTED_CELLS
            ),
        )
        for (game_id, provider, bookmaker, provider_timestamp_date), counts in sorted(
            grouped.items()
        )
    )
