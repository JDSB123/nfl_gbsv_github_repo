from datetime import UTC, datetime

from gbsv_nfl.canonical.bookmakers import BookClass
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.sharp_square import analyze_quotes


def _obs(
    bookmaker: str,
    *,
    line: float | None = -3.5,
    american_price: int = -110,
    minute: int = 0,
    observation_id: str | None = None,
) -> OddsObservation:
    stamp = datetime(2026, 9, 8, 20, minute, tzinfo=UTC)
    return OddsObservation(
        observation_id=observation_id or f"obs-{bookmaker}",
        game_id="game-1",
        provider="the-odds-api",
        provider_event_id="event-1",
        bookmaker=bookmaker,
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side="Seattle Seahawks",
        line=line,
        american_price=american_price,
        decimal_price=1.91,
        implied_probability_raw=0.5235602094,
        provider_timestamp_utc=stamp,
        ingested_at_utc=stamp,
        is_live=False,
        raw_payload_ref="raw-1",
    )


def test_pinnacle_is_sharp_display_even_if_bovada_printed_later() -> None:
    quotes = (
        _obs("pinnacle", line=-3.5, american_price=-104, minute=0),
        _obs("bovada", line=-3.0, american_price=-110, minute=5),
        _obs("draftkings", line=-3.0, american_price=-108, minute=4),
    )
    analysis = analyze_quotes(quotes)
    assert analysis.display is not None
    assert analysis.display.bookmaker == "pinnacle"
    assert analysis.sharp is not None and analysis.sharp.bookmaker == "pinnacle"
    assert analysis.square is not None and analysis.square.bookmaker == "draftkings"
    assert analysis.status == "sharp_vs_square"
    assert analysis.line_delta == -0.5
    assert analysis.sharp_book_count == 1
    assert analysis.square_book_count == 2


def test_square_only_is_explicit_when_pinnacle_missing() -> None:
    analysis = analyze_quotes((_obs("bovada"), _obs("fanduel", minute=1)))
    assert analysis.status == "square_only"
    assert analysis.sharp is None
    assert analysis.square is not None
    assert analysis.square.bookmaker == "fanduel"
    assert analysis.line_delta is None


def test_unknown_book_is_not_classified_sharp_or_square() -> None:
    analysis = analyze_quotes((_obs("sanitized-book"),))
    assert analysis.status == "unavailable"
    assert analysis.sharp is None
    assert analysis.square is None
    assert analysis.display is not None
    assert analysis.display.bookmaker == "sanitized-book"


def test_public_square_preferred_over_later_offshore_square() -> None:
    analysis = analyze_quotes(
        (
            _obs("draftkings", line=-3.0, minute=0),
            _obs("gtbets", line=-3.5, minute=9),
        )
    )
    assert analysis.square is not None
    assert analysis.square.bookmaker == "draftkings"
    assert BookClass.SQUARE.value == "square"


def test_stale_sharp_defers_display_to_fresh_square() -> None:
    """A book that stopped offering the market must not hide a fresh square print."""
    as_of = datetime(2026, 9, 10, 20, 0, tzinfo=UTC)
    sharp = _obs("lowvig", line=-4.0, american_price=100, minute=0)
    # _obs stamps 2026-09-08T20:00Z, which is 48h before as_of.
    square = OddsObservation(
        observation_id="obs-fanduel-fresh",
        game_id="game-1",
        provider="the-odds-api",
        provider_event_id="event-1",
        bookmaker="fanduel",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side="Seattle Seahawks",
        line=-4.5,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=0.5235602094,
        provider_timestamp_utc=datetime(2026, 9, 10, 19, 0, tzinfo=UTC),
        ingested_at_utc=datetime(2026, 9, 10, 19, 0, tzinfo=UTC),
        is_live=False,
        raw_payload_ref="raw-2",
    )
    analysis = analyze_quotes((sharp, square), as_of=as_of)
    assert analysis.display is not None
    assert analysis.display.bookmaker == "fanduel"
    assert analysis.sharp is not None and analysis.sharp.bookmaker == "lowvig"
    assert analysis.square is not None and analysis.square.bookmaker == "fanduel"
    assert analysis.status == "sharp_vs_square"


def test_fresh_sharp_still_displays_ahead_of_later_square() -> None:
    as_of = datetime(2026, 9, 8, 20, 10, tzinfo=UTC)
    analysis = analyze_quotes(
        (
            _obs("pinnacle", line=-3.5, american_price=-104, minute=0),
            _obs("draftkings", line=-3.0, american_price=-108, minute=4),
        ),
        as_of=as_of,
    )
    assert analysis.display is not None
    assert analysis.display.bookmaker == "pinnacle"


def test_stale_sharp_is_displayed_when_no_fresh_quote_exists() -> None:
    as_of = datetime(2026, 9, 10, 20, 0, tzinfo=UTC)
    analysis = analyze_quotes((_obs("lowvig"),), as_of=as_of)
    assert analysis.display is not None
    assert analysis.display.bookmaker == "lowvig"
    assert analysis.status == "sharp_only"
