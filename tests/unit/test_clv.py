from datetime import UTC, datetime, timedelta

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.clv import same_book_two_sided_clv

KICKOFF = datetime(2026, 9, 22, 0, tzinfo=UTC)


def _quote(
    stamp: datetime,
    side: str,
    price: float,
    *,
    market: Market = Market.MONEYLINE,
    line: float | None = None,
) -> OddsObservation:
    return OddsObservation(
        observation_id=f"{stamp.isoformat()}:{side}",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker="book",
        segment=Segment.FULL_GAME,
        market=market,
        side=side,
        line=line,
        american_price=None,
        decimal_price=price,
        implied_probability_raw=1 / price,
        provider_timestamp_utc=stamp,
        ingested_at_utc=stamp,
        is_live=False,
        raw_payload_ref="raw/test",
    )


def test_same_book_two_sided_moneyline_clv_is_signed_for_selection() -> None:
    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = (
        _quote(opening, "IND", 2.0),
        _quote(opening, "BAL", 2.0),
        _quote(closing, "IND", 1.8),
        _quote(closing, "BAL", 2.2),
    )

    result = same_book_two_sided_clv(
        observations,
        game_id="g1",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        bookmaker="book",
        home_team_id="IND",
        away_team_id="BAL",
        kickoff_utc=KICKOFF,
        selection_side="home",
    )

    assert result.available is True
    assert result.signed_clv is not None and result.signed_clv > 0
    assert result.beat_close is True
    assert result.open_timestamp_utc == opening.isoformat()
    assert result.close_timestamp_utc == closing.isoformat()


def test_clv_rejects_line_change_instead_of_assuming_equivalence() -> None:
    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = (
        _quote(opening, "IND", 1.91, market=Market.SPREAD, line=-2.5),
        _quote(opening, "BAL", 1.91, market=Market.SPREAD, line=2.5),
        _quote(closing, "IND", 1.91, market=Market.SPREAD, line=-3.5),
        _quote(closing, "BAL", 1.91, market=Market.SPREAD, line=3.5),
    )

    result = same_book_two_sided_clv(
        observations,
        game_id="g1",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        bookmaker="book",
        home_team_id="IND",
        away_team_id="BAL",
        kickoff_utc=KICKOFF,
        selection_side="home",
    )

    assert result.available is False
    assert result.reason == "line changed from -2.5 to -3.5; no line-value equivalence assumed"
    assert result.signed_clv is None


def test_clv_requires_two_complete_snapshots_and_valid_side() -> None:
    opening = KICKOFF - timedelta(hours=6)
    observations = (_quote(opening, "IND", 2.0),)
    result = same_book_two_sided_clv(
        observations,
        game_id="g1",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        bookmaker="book",
        home_team_id="IND",
        away_team_id="BAL",
        kickoff_utc=KICKOFF,
        selection_side="away",
    )
    assert result.available is False
    assert "fewer than two complete" in str(result.reason)

    with pytest.raises(ValueError, match="invalid"):
        same_book_two_sided_clv(
            observations,
            game_id="g1",
            segment=Segment.FULL_GAME,
            market=Market.MONEYLINE,
            bookmaker="book",
            home_team_id="IND",
            away_team_id="BAL",
            kickoff_utc=KICKOFF,
            selection_side="over",
        )


def test_clv_rejects_snapshot_ingested_after_kickoff() -> None:
    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = (
        _quote(opening, "IND", 2.0),
        _quote(opening, "BAL", 2.0),
        _quote(closing, "IND", 1.8).model_copy(
            update={"ingested_at_utc": KICKOFF + timedelta(minutes=1)}
        ),
        _quote(closing, "BAL", 2.2).model_copy(
            update={"ingested_at_utc": KICKOFF + timedelta(minutes=1)}
        ),
    )

    result = same_book_two_sided_clv(
        observations,
        game_id="g1",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        bookmaker="book",
        home_team_id="IND",
        away_team_id="BAL",
        kickoff_utc=KICKOFF,
        selection_side="home",
    )

    assert result.available is False
    assert "fewer than two complete" in str(result.reason)
