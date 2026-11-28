"""Board quote vs the displayed book's snapshots (2026-10-23 all-blocked card)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.market_quotes import MarketQuoteUnavailable, TwoSidedConsensus
from gbsv_nfl.evaluation.picks import (
    BOARD_QUOTE_METHOD,
    CELL_CONFIGS,
    _quote_for_prediction,
)
from gbsv_nfl.evaluation.stats_card_source import STATS_SOURCE
from gbsv_nfl.pricing.odds import american_to_decimal

BOARD_QUOTE_TS = datetime(2026, 10, 23, 4, 0, 1, tzinfo=UTC)
BOARD_BUILT = datetime(2026, 10, 23, 4, 55, tzinfo=UTC)
NOW = datetime(2026, 10, 23, 5, 17, tzinfo=UTC)
KICKOFF = datetime(2026, 10, 25, 17, 0, tzinfo=UTC)
GAME = SimpleNamespace(
    game_id="g1",
    home_team_id="NO",
    away_team_id="PIT",
    scheduled_start_utc=KICKOFF,
)
SPREAD = next(c for c in CELL_CONFIGS if c.segment == "FG" and c.market == "spread")
MONEYLINE = next(c for c in CELL_CONFIGS if c.segment == "FG" and c.market == "moneyline")


def _obs(
    side: str, line: float | None, american: int, ts: datetime, market: Market
) -> OddsObservation:
    dec = american_to_decimal(american)
    return OddsObservation(
        observation_id=f"{side}:{line}:{ts.isoformat()}:{market.value}",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="e1",
        bookmaker="pinnacle",
        segment=Segment.FULL_GAME,
        market=market,
        side=side,
        line=line,
        american_price=american,
        decimal_price=dec,
        implied_probability_raw=1.0 / dec,
        provider_timestamp_utc=ts,
        ingested_at_utc=ts,
        is_live=False,
        raw_payload_ref="raw/test",
    )


def _spread(line: float, home: int, away: int, ts: datetime) -> list[OddsObservation]:
    return [
        _obs("NO", line, home, ts, Market.SPREAD),
        _obs("PIT", -line, away, ts, Market.SPREAD),
    ]


def _prediction(
    line: float | None = 3.5,
    home: int = -118,
    away: int = 105,
    built: datetime | None = BOARD_BUILT,
) -> dict[str, Any]:
    return {
        "projection_source": STATS_SOURCE,
        "board_quote": {
            "bookmaker": "pinnacle",
            "quote_asof_utc": BOARD_QUOTE_TS.isoformat(),
            "line": line,
            "primary_price": home,
            "secondary_price": away,
            "board_built_utc": None if built is None else built.isoformat(),
        },
    }


def _quote(obs: list[OddsObservation], **kw: Any) -> TwoSidedConsensus | MarketQuoteUnavailable:
    return _quote_for_prediction(
        tuple(obs),
        prediction=kw.pop("prediction", _prediction()),
        game=GAME,
        config=kw.pop("config", SPREAD),
        now=kw.pop("now", NOW),
        max_quote_age_hours=8,
        research_line=None,
    )


def test_newer_unchanged_capture_does_not_block() -> None:
    later = BOARD_BUILT + timedelta(minutes=5)
    quote = _quote([*_spread(3.5, -118, 105, BOARD_QUOTE_TS), *_spread(3.5, -118, 105, later)])
    assert isinstance(quote, TwoSidedConsensus)
    assert quote.method == BOARD_QUOTE_METHOD
    assert quote.quote_asof_utc == BOARD_QUOTE_TS


def test_newer_small_price_move_is_within_tolerance() -> None:
    later = BOARD_BUILT + timedelta(minutes=5)
    quote = _quote([*_spread(3.5, -118, 105, BOARD_QUOTE_TS), *_spread(3.5, -120, 106, later)])
    assert isinstance(quote, TwoSidedConsensus)


def test_newer_material_price_move_blocks() -> None:
    later = BOARD_BUILT + timedelta(minutes=5)
    quote = _quote([*_spread(3.5, -118, 105, BOARD_QUOTE_TS), *_spread(3.5, -140, 120, later)])
    assert isinstance(quote, MarketQuoteUnavailable)
    assert "moved the price" in quote.reason


def test_newer_line_move_blocks() -> None:
    later = BOARD_BUILT + timedelta(minutes=5)
    quote = _quote([*_spread(3.5, -118, 105, BOARD_QUOTE_TS), *_spread(2.5, -110, -110, later)])
    assert isinstance(quote, MarketQuoteUnavailable)
    assert "moved the line 3.5 -> 2.5" in quote.reason


def test_board_quote_not_in_history_blocks() -> None:
    quote = _quote(_spread(3.5, -125, 110, BOARD_QUOTE_TS))
    assert isinstance(quote, MarketQuoteUnavailable)
    assert "snapshot at board build" in quote.reason


def test_stale_quote_blocks() -> None:
    quote = _quote(_spread(3.5, -118, 105, BOARD_QUOTE_TS), now=BOARD_QUOTE_TS + timedelta(hours=9))
    assert isinstance(quote, MarketQuoteUnavailable)


def test_missing_quote_blocks() -> None:
    quote = _quote([])
    assert isinstance(quote, MarketQuoteUnavailable)


def test_old_board_without_build_time_uses_quote_time() -> None:
    later = BOARD_QUOTE_TS + timedelta(minutes=30)
    quote = _quote(
        [*_spread(3.5, -118, 105, BOARD_QUOTE_TS), *_spread(3.5, -118, 105, later)],
        prediction=_prediction(built=None),
    )
    assert isinstance(quote, TwoSidedConsensus)


def test_moneyline_material_move_blocks() -> None:
    later = BOARD_BUILT + timedelta(minutes=5)
    obs = [
        _obs("NO", None, 156, BOARD_QUOTE_TS, Market.MONEYLINE),
        _obs("PIT", None, -179, BOARD_QUOTE_TS, Market.MONEYLINE),
        _obs("NO", None, 200, later, Market.MONEYLINE),
        _obs("PIT", None, -240, later, Market.MONEYLINE),
    ]
    quote = _quote(obs, config=MONEYLINE, prediction=_prediction(line=None, home=156, away=-179))
    assert isinstance(quote, MarketQuoteUnavailable)
    assert "moved the price" in quote.reason
