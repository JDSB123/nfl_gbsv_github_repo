"""Two-sided sportsbook consensus for a single segment-market cell.

This module never invents a market probability. A consensus is only produced when at
least one bookmaker quotes *both* sides of the cell, at the requested line, from a
pre-kickoff, non-live observation inside the allowed quote age window. Otherwise an
explicit ``MarketQuoteUnavailable`` with a human-readable reason is returned.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.pricing.odds import decimal_to_american, proportional_no_vig
from gbsv_nfl.pricing.sides import SideKey, classify_quote_side
from gbsv_nfl.pricing.snapshots import latest_two_sided_quotes

LINE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class TwoSidedConsensus:
    p_primary: float
    p_secondary: float
    primary_side: SideKey
    secondary_side: SideKey
    line: float | None
    book_count: int
    books: tuple[str, ...]
    quote_asof_utc: datetime
    method: str = "consensus_no_vig"
    primary_price_american: int | None = None
    secondary_price_american: int | None = None
    book_quote_asof_utc: tuple[tuple[str, datetime], ...] = ()


@dataclass(frozen=True, slots=True)
class MarketQuoteUnavailable:
    reason: str
    observed_lines: tuple[float, ...] = ()
    candidate_book_count: int = 0


def _sides_for_market(market: Market) -> tuple[SideKey, SideKey]:
    if market in {Market.MONEYLINE, Market.SPREAD}:
        return "home", "away"
    return "over", "under"


def _line_matches(observation_line: float | None, requested: float | None, side: SideKey) -> bool:
    if requested is None:
        return True
    if observation_line is None:
        return False
    expected = -requested if side == "away" else requested
    return abs(observation_line - expected) <= LINE_TOLERANCE


def consensus_for_cell(
    observations: tuple[OddsObservation, ...],
    *,
    game_id: str,
    segment: Segment,
    market: Market,
    home_team_id: str,
    away_team_id: str,
    as_of_utc: datetime,
    kickoff_utc: datetime,
    max_quote_age_hours: int,
    line: float | None,
) -> TwoSidedConsensus | MarketQuoteUnavailable:
    """Median no-vig probabilities across books quoting both sides at ``line``.

    ``line`` is expressed from the primary side's perspective: for spreads it is the home
    handicap (negative when home is favoured); for totals it is the total. Away spread
    quotes must equal ``-line``. Pass ``None`` for moneyline. For spread/total, ``None``
    selects the line quoted two-sided by the most books (ties -> the line closest to the
    median of candidate lines); the chosen line is returned on the consensus so callers
    price the model at exactly that line.
    """
    primary_side, secondary_side = _sides_for_market(market)
    window_start = as_of_utc - timedelta(hours=max_quote_age_hours)

    candidates: list[OddsObservation] = []
    observed_lines: set[float] = set()
    for observation in observations:
        if observation.game_id != game_id:
            continue
        if observation.segment is not segment or observation.market is not market:
            continue
        ts = observation.provider_timestamp_utc
        if (
            not is_pre_event_available(
                observation,
                as_of_utc=as_of_utc,
                kickoff_utc=kickoff_utc,
            )
            or ts < window_start
        ):
            continue
        candidates.append(observation)
        side = classify_quote_side(
            observation, home_team_id=home_team_id, away_team_id=away_team_id
        )
        if side is None:
            continue
        if side == primary_side and observation.line is not None:
            observed_lines.add(float(observation.line))

    books = sorted({observation.bookmaker for observation in candidates})
    if not books:
        return MarketQuoteUnavailable(
            reason=(
                f"no pre-kickoff non-live quotes for {segment.value}/{market.value} "
                f"within {max_quote_age_hours}h"
            )
        )

    snapshots = latest_two_sided_quotes(
        candidates, market=market, home_team_id=home_team_id, away_team_id=away_team_id
    )
    latest_by_book_side = {
        (book, side): observation
        for book, snapshot in snapshots.items()
        for side, observation in snapshot.items()
    }
    if line is None and market is not Market.MONEYLINE:
        line = _modal_two_sided_line(latest_by_book_side, books, primary_side, secondary_side)
        if line is None:
            return MarketQuoteUnavailable(
                reason=(
                    f"no bookmaker quotes both sides of {segment.value}/{market.value} at "
                    "a consistent line"
                ),
                observed_lines=tuple(sorted(observed_lines)),
                candidate_book_count=len(books),
            )

    primary_probs: list[float] = []
    secondary_probs: list[float] = []
    primary_prices: list[float] = []
    secondary_prices: list[float] = []
    used_books: list[str] = []
    oldest_ts: datetime | None = None
    book_timestamps: list[tuple[str, datetime]] = []
    for book in books:
        primary = latest_by_book_side.get((book, primary_side))
        secondary = latest_by_book_side.get((book, secondary_side))
        if primary is None or secondary is None:
            continue
        if not _line_matches(primary.line, line, primary_side):
            continue
        if not _line_matches(secondary.line, line, secondary_side):
            continue
        p_primary, p_secondary = proportional_no_vig(
            (primary.decimal_price, secondary.decimal_price)
        )
        primary_probs.append(p_primary)
        secondary_probs.append(p_secondary)
        primary_prices.append(primary.decimal_price)
        secondary_prices.append(secondary.decimal_price)
        used_books.append(book)
        book_ts = primary.provider_timestamp_utc
        book_timestamps.append((book, book_ts))
        oldest_ts = book_ts if oldest_ts is None else min(oldest_ts, book_ts)

    if not used_books or oldest_ts is None:
        line_text = "any line" if line is None else f"line={line}"
        return MarketQuoteUnavailable(
            reason=(
                f"no bookmaker quotes both sides of {segment.value}/{market.value} at {line_text}"
            ),
            observed_lines=tuple(sorted(observed_lines)),
            candidate_book_count=len(books),
        )

    return TwoSidedConsensus(
        p_primary=statistics.median(primary_probs),
        p_secondary=statistics.median(secondary_probs),
        primary_side=primary_side,
        secondary_side=secondary_side,
        line=line,
        book_count=len(used_books),
        books=tuple(used_books),
        # A consensus is no fresher than its oldest contributing bookmaker.
        quote_asof_utc=oldest_ts,
        primary_price_american=decimal_to_american(statistics.median(primary_prices)),
        secondary_price_american=decimal_to_american(statistics.median(secondary_prices)),
        book_quote_asof_utc=tuple(book_timestamps),
    )


def _modal_two_sided_line(
    latest_by_book_side: dict[tuple[str, SideKey], OddsObservation],
    books: list[str],
    primary_side: SideKey,
    secondary_side: SideKey,
) -> float | None:
    """Line (primary-side convention) quoted two-sided by the most books."""
    counts: dict[float, int] = {}
    for book in books:
        primary = latest_by_book_side.get((book, primary_side))
        secondary = latest_by_book_side.get((book, secondary_side))
        if primary is None or secondary is None or primary.line is None:
            continue
        candidate = float(primary.line)
        if not _line_matches(secondary.line, candidate, secondary_side):
            continue
        counts[candidate] = counts.get(candidate, 0) + 1
    if not counts:
        return None
    median_line = statistics.median(counts)
    return max(counts, key=lambda value: (counts[value], -abs(value - median_line)))
