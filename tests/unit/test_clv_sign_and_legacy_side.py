"""CLV is signed from the bet side; legacy records recover their side from quote evidence."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.pricing.odds import american_to_decimal
from gbsv_nfl.tracking.closing import attach_closing_lines, recover_legacy_selection_side
from gbsv_nfl.tracking.ledger import LEGACY_SIDE_SOURCE, BetRecord, BetRecordStore, clv

KICKOFF = datetime(2026, 10, 20, 0, 0, tzinfo=UTC)
NOW = KICKOFF - timedelta(hours=1)
CLOSE = KICKOFF - timedelta(minutes=15)


def _obs(
    side: str,
    line: float | None,
    *,
    ts: datetime = CLOSE,
    book: str = "test_book",
    price: int = -110,
    market: Market = Market.SPREAD,
    raw: str = "test-only/raw",
    flags: tuple[str, ...] = (),
) -> OddsObservation:
    decimal = american_to_decimal(price)
    return OddsObservation(
        observation_id=f"test-only:{book}:{side}:{line}:{ts}:{raw}",
        game_id="test-only-game",
        provider="test-only-provider",
        provider_event_id="test-only-event",
        bookmaker=book,
        segment=Segment.FULL_GAME,
        market=market,
        side=side,
        line=line,
        american_price=price,
        decimal_price=decimal,
        implied_probability_raw=1 / decimal,
        provider_timestamp_utc=ts,
        ingested_at_utc=ts,
        is_live=False,
        raw_payload_ref=raw,
        source_quality_flags=flags,
    )


def _record(**changes: Any) -> BetRecord:
    record = BetRecord(
        bet_id="test-only-bet",
        game_id="test-only-game",
        season=2026,
        week=7,
        home_team_id="SEA",
        away_team_id="DEN",
        kickoff_utc=KICKOFF,
        segment="FG",
        market="spread",
        published_at_utc=KICKOFF - timedelta(hours=24),
        model_probability=0.55,
        model_family="test-only",
        bookmaker="test_book",
        line=-3.0,
        american_price=-110,
        implied_probability_book=110 / 210,
        edge=0.03,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="test-only",
        selection_side="home",
        opening_no_vig_probability=0.5,
    )
    return replace(record, **changes)


def _attach(tmp_path: Path, observations: list[OddsObservation]) -> int:
    return attach_closing_lines(
        tmp_path,
        observations,
        game_id="test-only-game",
        kickoff_utc=KICKOFF,
        home_team_id="SEA",
        away_team_id="DEN",
    )


PUBLISHED = KICKOFF - timedelta(hours=24)
ENTRY_TS = PUBLISHED - timedelta(minutes=5)


@pytest.mark.parametrize(
    "market,side,entry,close,expected",
    [
        # Spread lines are the selected side's own handicap.
        ("spread", "home", -3.0, -4.0, 1.0),  # home -3 beat a -4 close
        ("spread", "home", -4.0, -3.0, -1.0),
        ("spread", "away", 4.0, 3.0, 1.0),  # away +4 beat a +3 close
        ("spread", "away", 3.0, 4.0, -1.0),
        ("total", "over", 44.0, 45.0, 1.0),
        ("total", "over", 45.0, 44.0, -1.0),
        ("total", "under", 45.0, 44.0, 1.0),
        ("total", "under", 44.0, 45.0, -1.0),
        ("home_team_total", "under", 24.5, 23.5, 1.0),
        ("away_team_total", "over", 20.5, 21.5, 1.0),
    ],
)
def test_points_clv_sign_is_from_bet_side(
    market: str, side: str, entry: float, close: float, expected: float
) -> None:
    record = _record(market=market, selection_side=side, line=entry)
    points, _ = clv(record, close, None)
    assert points == expected


@pytest.mark.parametrize("side", ["home", "away", "over", "under"])
def test_probability_clv_positive_when_selected_side_shortens(side: str) -> None:
    market = "moneyline" if side in {"home", "away"} else "total"
    line = None if market == "moneyline" else 44.0
    record = _record(market=market, selection_side=side, line=line, opening_no_vig_probability=0.48)
    assert clv(record, line, 0.53)[1] == pytest.approx(0.05)
    assert clv(record, line, 0.43)[1] == pytest.approx(-0.05)


def test_clv_unavailable_without_valid_side() -> None:
    assert clv(_record(selection_side=None), -4.0, 0.5) == (None, None)
    assert clv(_record(selection_side="over"), -4.0, 0.5) == (None, None)


def _legacy(**changes: Any) -> BetRecord:
    return _record(selection_side=None, published_at_utc=PUBLISHED, **changes)


def test_legacy_side_prefers_primary_when_its_quote_matches() -> None:
    quotes = [
        _obs("Over", 44.0, ts=ENTRY_TS, market=Market.TOTAL),
        _obs("Under", 44.0, ts=ENTRY_TS, market=Market.TOTAL),
    ]
    record = _legacy(market="total", line=44.0)
    assert (
        recover_legacy_selection_side(record, quotes, home_team_id="SEA", away_team_id="DEN")
        == "over"
    )


def test_legacy_side_uses_complement_only_when_only_it_matches() -> None:
    quotes = [_obs("SEA", -3.0, ts=ENTRY_TS), _obs("DEN", 3.0, ts=ENTRY_TS)]
    record = _legacy(line=3.0)
    assert (
        recover_legacy_selection_side(record, quotes, home_team_id="SEA", away_team_id="DEN")
        == "away"
    )


@pytest.mark.parametrize(
    "quote",
    [
        _obs("SEA", -3.0, ts=PUBLISHED + timedelta(minutes=1)),  # after publication
        _obs("SEA", -3.0, ts=ENTRY_TS, book="other_book"),  # another book
        _obs("SEA", -3.0, ts=ENTRY_TS, price=-105),  # another price
        _obs("SEA", -3.5, ts=ENTRY_TS),  # another line
    ],
)
def test_legacy_side_requires_exact_pre_publication_evidence(quote: OddsObservation) -> None:
    assert (
        recover_legacy_selection_side(
            _legacy(),
            [quote],
            home_team_id="SEA",
            away_team_id="DEN",
        )
        is None
    )


def test_legacy_record_gets_closing_line_and_side_provenance(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_legacy(),))
    quotes = [
        _obs("SEA", -3.0, ts=ENTRY_TS),
        _obs("DEN", 3.0, ts=ENTRY_TS),
        _obs("SEA", -4.0),
        _obs("DEN", 4.0),
    ]
    assert _attach(tmp_path, quotes) == 1
    record = store.all()[0]
    assert record.selection_side == "home"
    assert record.selection_side_source == LEGACY_SIDE_SOURCE
    assert record.closing_line == -4.0
    assert record.clv_points == 1.0


def test_recover_never_overwrites_recorded_side(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((replace(_record(), selection_side="away"),))
    assert store.recover_selection_side("test-only-bet", "home") is False
    assert store.all()[0].selection_side == "away"
