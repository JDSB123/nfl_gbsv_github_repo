from datetime import UTC, datetime, timedelta

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.market_quotes import (
    MarketQuoteUnavailable,
    TwoSidedConsensus,
    consensus_for_cell,
)
from gbsv_nfl.pricing.sides import classify_quote_side, classify_team_side

KICKOFF = datetime(2026, 9, 10, 0, 20, tzinfo=UTC)
NOW = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
TS = datetime(2026, 9, 9, 22, 0, tzinfo=UTC)


def _obs(
    *,
    segment: Segment = Segment.FULL_GAME,
    market: Market,
    side: str,
    decimal_price: float,
    line: float | None = None,
    bookmaker: str = "dk",
    ts: datetime = TS,
    is_live: bool = False,
    game_id: str = "g1",
) -> OddsObservation:
    return OddsObservation(
        observation_id=f"{game_id}:{bookmaker}:{segment.value}:{market.value}:{side}:{ts}:{line}",
        game_id=game_id,
        provider="the_odds_api",
        provider_event_id="e1",
        bookmaker=bookmaker,
        segment=segment,
        market=market,
        side=side,
        line=line,
        american_price=None,
        decimal_price=decimal_price,
        implied_probability_raw=1 / decimal_price,
        provider_timestamp_utc=ts,
        ingested_at_utc=ts,
        is_live=is_live,
        raw_payload_ref="raw",
    )


def test_classify_team_side_uses_canonical_aliases() -> None:
    assert classify_team_side("Seattle Seahawks", home_team_id="SEA", away_team_id="DEN") == "home"
    assert classify_team_side("DEN", home_team_id="SEA", away_team_id="DEN") == "away"
    assert classify_team_side("Broncos:Over", home_team_id="SEA", away_team_id="DEN") == "away"
    assert classify_team_side("Chicago Bears", home_team_id="SEA", away_team_id="DEN") is None
    assert classify_team_side("", home_team_id="SEA", away_team_id="DEN") is None


def test_classify_quote_side_per_market() -> None:
    kwargs = {"home_team_id": "SEA", "away_team_id": "DEN"}
    home_spread = _obs(market=Market.SPREAD, side="Seattle Seahawks", decimal_price=1.9)
    assert classify_quote_side(home_spread, **kwargs) == "home"
    under = _obs(market=Market.TOTAL, side="Under", decimal_price=1.9)
    assert classify_quote_side(under, **kwargs) == "under"
    home_tt = _obs(market=Market.HOME_TEAM_TOTAL, side="Seattle Seahawks:Over", decimal_price=1.9)
    assert classify_quote_side(home_tt, **kwargs) == "over"
    # A home-team-total quote naming the away team is rejected, not guessed.
    wrong_team = _obs(market=Market.HOME_TEAM_TOTAL, side="Denver Broncos:Over", decimal_price=1.9)
    assert classify_quote_side(wrong_team, **kwargs) is None
    team_on_total = _obs(market=Market.TOTAL, side="Seattle Seahawks", decimal_price=1.9)
    assert classify_quote_side(team_on_total, **kwargs) is None


def _consensus(
    observations: list[OddsObservation], *, market: Market, line: float | None
) -> TwoSidedConsensus | MarketQuoteUnavailable:
    return consensus_for_cell(
        tuple(observations),
        game_id="g1",
        segment=Segment.FULL_GAME,
        market=market,
        home_team_id="SEA",
        away_team_id="DEN",
        as_of_utc=NOW,
        kickoff_utc=KICKOFF,
        max_quote_age_hours=8,
        line=line,
    )


def test_consensus_moneyline_median_across_books_no_vig() -> None:
    observations = [
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.8, bookmaker="a"),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=2.1, bookmaker="a"),
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.9, bookmaker="b"),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=2.0, bookmaker="b"),
        # one-sided book must be ignored
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.5, bookmaker="c"),
    ]
    result = _consensus(observations, market=Market.MONEYLINE, line=None)
    assert isinstance(result, TwoSidedConsensus)
    assert result.books == ("a", "b")
    assert result.book_count == 2
    assert result.p_primary + result.p_secondary == pytest.approx(1.0)
    # book a: 0.5385, book b: 0.5128 -> median of two = 0.5256
    assert result.p_primary == pytest.approx(0.5256, abs=1e-3)
    assert result.quote_asof_utc == TS
    assert result.method == "consensus_no_vig"
    # median raw book prices per side (a: 1.8/2.1, b: 1.9/2.0 -> 1.85/2.05) in American odds
    assert result.primary_price_american == -118
    assert result.secondary_price_american == 105


def test_consensus_spread_requires_matching_home_and_negated_away_line() -> None:
    observations = [
        _obs(market=Market.SPREAD, side="Seattle Seahawks", line=-3.0, decimal_price=1.91),
        _obs(market=Market.SPREAD, side="Denver Broncos", line=3.0, decimal_price=1.91),
    ]
    ok = _consensus(observations, market=Market.SPREAD, line=-3.0)
    assert isinstance(ok, TwoSidedConsensus)
    assert ok.p_primary == pytest.approx(0.5)

    mismatch = _consensus(observations, market=Market.SPREAD, line=-2.5)
    assert isinstance(mismatch, MarketQuoteUnavailable)
    assert "line=-2.5" in mismatch.reason
    assert mismatch.observed_lines == (-3.0,)
    assert mismatch.candidate_book_count == 1

    # away line that is not the negation of the home line is not a two-sided quote
    bad_away = [
        observations[0],
        _obs(market=Market.SPREAD, side="Denver Broncos", line=3.5, decimal_price=1.91),
    ]
    assert isinstance(_consensus(bad_away, market=Market.SPREAD, line=-3.0), MarketQuoteUnavailable)


def test_consensus_with_no_line_selects_modal_two_sided_line() -> None:
    def pair(book: str, home_line: float, home_price: float = 1.91) -> list[OddsObservation]:
        return [
            _obs(
                market=Market.SPREAD,
                side="Seattle Seahawks",
                line=home_line,
                decimal_price=home_price,
                bookmaker=book,
            ),
            _obs(
                market=Market.SPREAD,
                side="Denver Broncos",
                line=-home_line,
                decimal_price=1.91,
                bookmaker=book,
            ),
        ]

    observations = [
        *pair("a", -3.0),
        *pair("b", -3.0, home_price=1.80),
        *pair("c", -2.5),
        # one-sided book at -3.5 must not count toward the modal line
        _obs(
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-3.5,
            decimal_price=1.5,
            bookmaker="d",
        ),
    ]
    result = _consensus(observations, market=Market.SPREAD, line=None)
    assert isinstance(result, TwoSidedConsensus)
    assert result.line == -3.0
    assert result.books == ("a", "b")

    # tie between -3.0 and -2.5 (one book each) -> closest to the median of candidates
    tied = [*pair("a", -3.0), *pair("c", -2.5), *pair("e", -1.0)]
    tied_result = _consensus(tied, market=Market.SPREAD, line=None)
    assert isinstance(tied_result, TwoSidedConsensus)
    assert tied_result.line == -2.5


def test_consensus_with_no_line_reports_when_no_book_is_two_sided() -> None:
    observations = [
        _obs(market=Market.TOTAL, side="Over", line=44.5, decimal_price=1.91, bookmaker="a"),
        _obs(market=Market.TOTAL, side="Under", line=45.5, decimal_price=1.91, bookmaker="a"),
    ]
    result = _consensus(observations, market=Market.TOTAL, line=None)
    assert isinstance(result, MarketQuoteUnavailable)
    assert "no bookmaker quotes both sides" in result.reason
    assert result.observed_lines == (44.5,)
    assert result.candidate_book_count == 1


def test_consensus_uses_latest_quote_per_book_side() -> None:
    older = datetime(2026, 9, 9, 20, 0, tzinfo=UTC)
    observations = [
        _obs(market=Market.TOTAL, side="Over", line=44.5, decimal_price=1.5, ts=older),
        _obs(market=Market.TOTAL, side="Under", line=44.5, decimal_price=2.6, ts=older),
        _obs(market=Market.TOTAL, side="Over", line=44.5, decimal_price=1.91),
        _obs(market=Market.TOTAL, side="Under", line=44.5, decimal_price=1.91),
    ]
    result = _consensus(observations, market=Market.TOTAL, line=44.5)
    assert isinstance(result, TwoSidedConsensus)
    assert result.p_primary == pytest.approx(0.5)
    assert result.quote_asof_utc == TS


def test_consensus_excludes_live_future_stale_and_post_kickoff_quotes() -> None:
    post_kickoff = datetime(2026, 9, 10, 1, 0, tzinfo=UTC)
    future = datetime(2026, 9, 9, 23, 30, tzinfo=UTC)
    stale = datetime(2026, 9, 9, 10, 0, tzinfo=UTC)
    observations = [
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.9, is_live=True),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=1.9, is_live=True),
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.9, ts=post_kickoff),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=1.9, ts=post_kickoff),
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.9, ts=future),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=1.9, ts=future),
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.9, ts=stale),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=1.9, ts=stale),
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.9, game_id="other"),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=1.9, game_id="other"),
    ]
    result = _consensus(observations, market=Market.MONEYLINE, line=None)
    assert isinstance(result, MarketQuoteUnavailable)
    assert result.reason.startswith("no pre-kickoff non-live quotes")


def test_consensus_excludes_quote_ingested_after_as_of() -> None:
    late_ingestion = NOW + timedelta(minutes=1)
    observations = [
        _obs(market=Market.MONEYLINE, side="Seattle Seahawks", decimal_price=1.9).model_copy(
            update={"ingested_at_utc": late_ingestion}
        ),
        _obs(market=Market.MONEYLINE, side="Denver Broncos", decimal_price=1.9).model_copy(
            update={"ingested_at_utc": late_ingestion}
        ),
    ]

    result = _consensus(observations, market=Market.MONEYLINE, line=None)

    assert isinstance(result, MarketQuoteUnavailable)
    assert result.reason.startswith("no pre-kickoff non-live quotes")
