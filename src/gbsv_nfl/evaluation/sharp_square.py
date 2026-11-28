"""Sharp vs square quote selection. Class is a prior, not a betting signal."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from gbsv_nfl.canonical.bookmakers import BookClass, book_class
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.pipeline.board_stale import STALE_QUOTE_MAX_AGE

SHARP_CLASSES = frozenset({BookClass.SHARP, BookClass.REDUCED_JUICE})
SQUARE_CLASSES = frozenset({BookClass.SQUARE})
PUBLIC_SQUARE_KEYS = frozenset(
    {"draftkings", "fanduel", "betmgm", "williamhill_us", "espnbet", "fanatics"}
)


def cell_quotes(
    observations: Sequence[OddsObservation],
    game_id: str,
    segment: Segment,
    market: Market,
    as_of: datetime,
    kickoff: datetime,
) -> tuple[OddsObservation, ...]:
    return tuple(
        observation
        for observation in observations
        if observation.game_id == game_id
        and observation.segment is segment
        and observation.market is market
        and is_pre_event_available(
            observation,
            as_of_utc=as_of,
            kickoff_utc=kickoff,
        )
    )


def _latest(
    quotes: Sequence[OddsObservation],
    classes: frozenset[BookClass],
    *,
    prefer_sharp: bool = False,
    prefer_keys: frozenset[str] | None = None,
) -> OddsObservation | None:
    matched = [quote for quote in quotes if book_class(quote.bookmaker) in classes]
    if not matched:
        return None
    if prefer_sharp:
        sharp_only = [
            quote for quote in matched if book_class(quote.bookmaker) is BookClass.SHARP
        ]
        if sharp_only:
            matched = sharp_only
    if prefer_keys:
        preferred = [quote for quote in matched if quote.bookmaker in prefer_keys]
        if preferred:
            matched = preferred
    return max(matched, key=lambda item: (item.provider_timestamp_utc, item.bookmaker))


@dataclass(frozen=True, slots=True)
class SharpSquareAnalysis:
    display: OddsObservation | None
    sharp: OddsObservation | None
    square: OddsObservation | None
    status: str
    line_delta: float | None
    price_delta: int | None
    sharp_book_count: int
    square_book_count: int


def _is_fresh(
    quote: OddsObservation | None,
    as_of: datetime,
    max_age: timedelta,
) -> bool:
    """True when a quote exists and its provider timestamp is within ``max_age`` of ``as_of``."""
    if quote is None:
        return False
    age = as_of - quote.provider_timestamp_utc
    return timedelta(0) <= age <= max_age


def analyze_quotes(
    quotes: Sequence[OddsObservation],
    *,
    as_of: datetime | None = None,
    max_age: timedelta | None = None,
) -> SharpSquareAnalysis:
    """Pick a sharp print and a square print. Never invent a missing side.

    When ``as_of`` is provided, the displayed quote prefers a fresh sharp print,
    then a fresh square print, then any other fresh print. A stale sharp/reduced-juice
    quote is not shown ahead of a fresh book if a book stopped offering the market.
    Sharp/square diagnostics still use each class's latest print. ``max_age`` defaults
    to the board's 24h stale-quote window and is not raised.
    """
    sharp = _latest(quotes, SHARP_CLASSES, prefer_sharp=True)
    square = _latest(quotes, SQUARE_CLASSES, prefer_keys=PUBLIC_SQUARE_KEYS)
    if as_of is None:
        display = sharp or square
    else:
        age = max_age if max_age is not None else STALE_QUOTE_MAX_AGE
        as_of = as_of if as_of.tzinfo is not None else as_of.replace(tzinfo=UTC)
        fresh_other = [
            quote
            for quote in quotes
            if _is_fresh(quote, as_of, age) and quote is not sharp and quote is not square
        ]
        latest_fresh_other = (
            max(fresh_other, key=lambda item: (item.provider_timestamp_utc, item.bookmaker))
            if fresh_other
            else None
        )
        display = (
            (sharp if _is_fresh(sharp, as_of, age) else None)
            or (square if _is_fresh(square, as_of, age) else None)
            or latest_fresh_other
            or sharp
            or square
        )
    if display is None and quotes:
        display = max(quotes, key=lambda item: (item.provider_timestamp_utc, item.bookmaker))
    if sharp is not None and square is not None:
        status = "sharp_vs_square"
    elif sharp is not None:
        status = "sharp_only"
    elif square is not None:
        status = "square_only"
    else:
        status = "unavailable"
    line_delta: float | None = None
    if (
        sharp is not None
        and square is not None
        and sharp.line is not None
        and square.line is not None
    ):
        line_delta = sharp.line - square.line
    price_delta: int | None = None
    if (
        sharp is not None
        and square is not None
        and sharp.american_price is not None
        and square.american_price is not None
    ):
        price_delta = sharp.american_price - square.american_price
    return SharpSquareAnalysis(
        display=display,
        sharp=sharp,
        square=square,
        status=status,
        line_delta=line_delta,
        price_delta=price_delta,
        sharp_book_count=len(
            {quote.bookmaker for quote in quotes if book_class(quote.bookmaker) in SHARP_CLASSES}
        ),
        square_book_count=len(
            {quote.bookmaker for quote in quotes if book_class(quote.bookmaker) in SQUARE_CLASSES}
        ),
    )
