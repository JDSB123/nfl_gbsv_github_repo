"""Versioned 15-cell prediction object. Always emits every cell."""

from collections.abc import Sequence
from datetime import UTC, datetime

from gbsv_nfl.canonical.bookmakers import book_class
from gbsv_nfl.canonical.clock import ensure_utc
from gbsv_nfl.domain.markets import EXPECTED_CELLS, EXPECTED_CELLS_PER_GAME, Market, Segment
from gbsv_nfl.domain.models import (
    AvailabilityStatus,
    CanonicalGame,
    DecisionStatus,
    FrozenModel,
    MarketState,
    OddsObservation,
    UtcDatetime,
    complete_market_states,
    is_pre_event_available,
)
from gbsv_nfl.evaluation.cells import build_game_cells
from gbsv_nfl.evaluation.policy import MODEL_VERSION, locked_family
from gbsv_nfl.evaluation.sharp_square import analyze_quotes, cell_quotes
from gbsv_nfl.pricing.sides import SideKey, classify_quote_side
from gbsv_nfl.pricing.snapshots import latest_two_sided_quotes, snapshot_key


class PredictionCell(FrozenModel):
    game_id: str
    season: int
    week: int | None
    home_team_id: str
    away_team_id: str
    kickoff_utc: UtcDatetime
    segment: Segment
    market: Market
    availability: AvailabilityStatus
    decision: DecisionStatus
    model_version: str
    model_family: str
    provider: str | None = None
    bookmaker: str | None = None
    book_class: str | None = None
    line: float | None = None
    american_price: int | None = None
    decimal_price: float | None = None
    as_of_utc: UtcDatetime
    quote_timestamp_utc: UtcDatetime | None = None
    freshness_seconds: int | None = None
    p_model: float | None = None
    p_market_no_vig: float | None = None
    edge: float | None = None
    expected_value: float | None = None
    clv: float | None = None
    clv_unavailable_reason: str | None = None
    completeness: float = 0.0
    reason: str | None = None
    warnings: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    sharp_bookmaker: str | None = None
    sharp_line: float | None = None
    sharp_american_price: int | None = None
    square_bookmaker: str | None = None
    square_line: float | None = None
    square_american_price: int | None = None
    sharp_square_status: str = "unavailable"
    sharp_square_line_delta: float | None = None
    sharp_square_price_delta: int | None = None
    sharp_book_count: int = 0
    square_book_count: int = 0
    # Same book's complementary side (away / under) at the same line, for two-way no-vig.
    opposite_american_price: int | None = None
    selection_side: str | None = None
    quote_observation_id: str | None = None
    quote_raw_payload_ref: str | None = None
    quote_provider_event_id: str | None = None


_OPPOSITE: dict[SideKey, SideKey] = {
    "home": "away",
    "away": "home",
    "over": "under",
    "under": "over",
}


def _opposite_price(
    quote: OddsObservation | None,
    quotes: Sequence[OddsObservation],
    primary_side: SideKey | None,
    game: CanonicalGame,
) -> int | None:
    """Complementary price from the selected quote's exact complete snapshot."""
    if quote is None or primary_side is None:
        return None
    snapshot = latest_two_sided_quotes(
        quotes,
        market=quote.market,
        home_team_id=game.home_team_id,
        away_team_id=game.away_team_id,
    ).get(quote.bookmaker)
    if snapshot is None:
        return None
    selected = snapshot.get(primary_side)
    if selected is None or snapshot_key(selected) != snapshot_key(quote):
        return None
    if selected.line != quote.line or selected.decimal_price != quote.decimal_price:
        return None
    return snapshot[_OPPOSITE[primary_side]].american_price


def _two_print_count(
    observations: Sequence[OddsObservation],
    game_id: str,
    segment: Segment,
    market: Market,
    bookmaker: str | None,
    as_of: datetime,
    kickoff: datetime,
) -> int:
    if not bookmaker:
        return 0
    stamps = {
        observation.provider_timestamp_utc
        for observation in observations
        if observation.game_id == game_id
        and observation.segment is segment
        and observation.market is market
        and observation.bookmaker == bookmaker
        and is_pre_event_available(
            observation,
            as_of_utc=as_of,
            kickoff_utc=kickoff,
        )
    }
    return len(stamps)


def build_prediction_cells(
    game: CanonicalGame,
    observations: Sequence[OddsObservation],
    *,
    as_of_utc: datetime | None = None,
    model_version: str = MODEL_VERSION,
) -> tuple[PredictionCell, ...]:
    as_of = ensure_utc(as_of_utc, "as_of_utc") if as_of_utc is not None else datetime.now(UTC)
    states = build_game_cells(game, observations, as_of_utc=as_of)
    if len(states) != EXPECTED_CELLS_PER_GAME:
        raise RuntimeError("prediction board must contain exactly 15 cells")
    quoted = sum(state.availability is AvailabilityStatus.AVAILABLE for state in states)
    completeness = quoted / EXPECTED_CELLS_PER_GAME
    cells: list[PredictionCell] = []
    by_key: dict[tuple[Segment, Market], MarketState] = {
        (state.segment, state.market): state for state in states
    }
    for expected in EXPECTED_CELLS:
        state = by_key[(expected.segment, expected.market)]
        family = locked_family(state.segment, state.market)
        quotes = cell_quotes(
            observations,
            game.game_id,
            state.segment,
            state.market,
            as_of,
            game.scheduled_start_utc,
        )
        # Board lines are home-handicap / over-total. Prefer the primary side so
        # display does not randomly surface the complementary away/under print.
        primary_side: SideKey | None = (
            "home"
            if state.market in {Market.SPREAD, Market.MONEYLINE}
            else "over"
            if state.market in {Market.TOTAL, Market.HOME_TEAM_TOTAL, Market.AWAY_TEAM_TOTAL}
            else None
        )
        all_quotes = tuple(quotes)
        if primary_side is not None:
            primary_quotes = tuple(
                quote
                for quote in quotes
                if classify_quote_side(
                    quote,
                    home_team_id=game.home_team_id,
                    away_team_id=game.away_team_id,
                )
                == primary_side
            )
            quotes = primary_quotes
        analysis = analyze_quotes(quotes, as_of=as_of)
        quote = analysis.display
        opposite_price = _opposite_price(quote, all_quotes, primary_side, game)
        prints = _two_print_count(
            observations,
            game.game_id,
            state.segment,
            state.market,
            quote.bookmaker if quote else state.bookmaker,
            as_of,
            game.scheduled_start_utc,
        )
        warnings: list[str] = []
        clv_reason = "no two distinct pre-kickoff prints on the same book"
        if family == "unavailable":
            warnings.append("locked family is unavailable; do not infer from other segments")
        if state.availability is AvailabilityStatus.AVAILABLE:
            warnings.append("quoted; production decision remains PASS")
        if analysis.status == "sharp_vs_square":
            warnings.append("sharp vs square is diagnostic; it does not change PASS")
        freshness = None
        if quote is not None:
            freshness = int((as_of - quote.provider_timestamp_utc).total_seconds())
        if prints >= 2:
            clv_reason = "two prints present; live board does not invent signed CLV"
        cells.append(
            PredictionCell(
                game_id=game.game_id,
                season=game.season,
                week=game.week,
                home_team_id=game.home_team_id,
                away_team_id=game.away_team_id,
                kickoff_utc=game.scheduled_start_utc,
                segment=state.segment,
                market=state.market,
                availability=state.availability
                if quote is not None
                else AvailabilityStatus.UNAVAILABLE,
                decision=state.decision,
                model_version=model_version,
                model_family=family,
                provider=quote.provider if quote else state.provider,
                bookmaker=quote.bookmaker if quote else state.bookmaker,
                book_class=(
                    book_class(quote.bookmaker).value
                    if quote is not None
                    else (book_class(state.bookmaker).value if state.bookmaker else None)
                ),
                line=quote.line if quote else None,
                american_price=quote.american_price if quote else None,
                decimal_price=quote.decimal_price if quote else None,
                as_of_utc=as_of,
                quote_timestamp_utc=quote.provider_timestamp_utc if quote else None,
                freshness_seconds=freshness,
                p_model=None,
                p_market_no_vig=None,
                edge=None,
                expected_value=None,
                clv=None,
                clv_unavailable_reason=clv_reason,
                completeness=completeness,
                reason=state.reason if quote is not None else "no primary-side quote at as-of",
                warnings=tuple(warnings),
                provenance=(quote.raw_payload_ref, quote.observation_id)
                if quote
                else state.provenance,
                sharp_bookmaker=analysis.sharp.bookmaker if analysis.sharp else None,
                sharp_line=analysis.sharp.line if analysis.sharp else None,
                sharp_american_price=(analysis.sharp.american_price if analysis.sharp else None),
                square_bookmaker=analysis.square.bookmaker if analysis.square else None,
                square_line=analysis.square.line if analysis.square else None,
                opposite_american_price=opposite_price,
                selection_side=(
                    classify_quote_side(
                        quote, home_team_id=game.home_team_id, away_team_id=game.away_team_id
                    )
                    if quote is not None
                    else None
                ),
                quote_observation_id=quote.observation_id if quote else None,
                quote_raw_payload_ref=quote.raw_payload_ref if quote else None,
                quote_provider_event_id=quote.provider_event_id if quote else None,
                square_american_price=(analysis.square.american_price if analysis.square else None),
                sharp_square_status=analysis.status,
                sharp_square_line_delta=analysis.line_delta,
                sharp_square_price_delta=analysis.price_delta,
                sharp_book_count=analysis.sharp_book_count,
                square_book_count=analysis.square_book_count,
            )
        )
    if len(cells) != EXPECTED_CELLS_PER_GAME:
        raise RuntimeError("prediction board lost a cell")
    return tuple(cells)


def complete_unavailable_board(
    game: CanonicalGame,
    *,
    as_of_utc: datetime,
    reason: str,
    provenance: tuple[str, ...],
) -> tuple[PredictionCell, ...]:
    states = complete_market_states(
        game.game_id,
        {},
        unavailable_reason=reason,
        provenance=provenance,
    )
    return tuple(
        PredictionCell(
            game_id=game.game_id,
            season=game.season,
            week=game.week,
            home_team_id=game.home_team_id,
            away_team_id=game.away_team_id,
            kickoff_utc=game.scheduled_start_utc,
            segment=state.segment,
            market=state.market,
            availability=state.availability,
            decision=state.decision,
            model_version=MODEL_VERSION,
            model_family=locked_family(state.segment, state.market),
            as_of_utc=as_of_utc,
            clv=None,
            clv_unavailable_reason="no observations",
            completeness=0.0,
            reason=state.reason,
            warnings=("no direct quotes at as-of",),
            provenance=state.provenance,
            sharp_square_status="unavailable",
        )
        for state in states
    )
