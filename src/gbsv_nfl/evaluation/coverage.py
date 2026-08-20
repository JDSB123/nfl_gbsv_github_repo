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

@dataclass(frozen=True, slots=True)
class FreshnessReport:
    last_observation_utc: str | None
    observation_count: int
    games_covered: int
    quoted_cell_count_distribution: dict[int, int]
    provider: str
    date: str

def generate_freshness_report(
    observations: tuple[OddsObservation, ...], provider: str, date_str: str
) -> FreshnessReport:
    if not observations:
        return FreshnessReport(
            last_observation_utc=None,
            observation_count=0,
            games_covered=0,
            quoted_cell_count_distribution={},
            provider=provider,
            date=date_str,
        )
    
    last_obs_utc = max(obs.provider_timestamp_utc for obs in observations)
    games = len({obs.game_id for obs in observations})
    
    event_books = coverage_by_event_book_date(observations)
    dist = Counter(eb.quoted_cell_count for eb in event_books)
    
    return FreshnessReport(
        last_observation_utc=last_obs_utc.isoformat(),
        observation_count=len(observations),
        games_covered=games,
        quoted_cell_count_distribution=dict(sorted(dist.items())),
        provider=provider,
        date=date_str,
    )
