"""Tests for closing line attachment."""

from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.tracking.closing import attach_closing_lines
from gbsv_nfl.tracking.ledger import BetRecord, BetRecordStore


def _observation(
    *,
    game_id: str = "2026_01_PHI_SF",
    bookmaker: str = "pinnacle",
    segment: Segment = Segment.FULL_GAME,
    market: Market = Market.SPREAD,
    line: float | None = -3.5,
    american_price: int = -110,
    provider_timestamp_utc: datetime,
    side: str = "SF",
) -> OddsObservation:
    return OddsObservation(
        observation_id=f"obs-{provider_timestamp_utc.isoformat()}",
        game_id=game_id,
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker=bookmaker,
        segment=segment,
        market=market,
        side=side,
        line=line,
        american_price=american_price,
        decimal_price=1.91,
        implied_probability_raw=0.5235,
        provider_timestamp_utc=provider_timestamp_utc,
        ingested_at_utc=provider_timestamp_utc,
        is_live=False,
        raw_payload_ref="raw/test.json",
    )


def test_attach_closing_lines_uses_pinnacle_closing_line(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
        selection_side="home",
        opening_no_vig_probability=0.5,
    )
    store.persist((record,))

    opening = _observation(
        game_id="2026_01_PHI_SF",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        provider_timestamp_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        side="SF",
    )
    closing = _observation(
        game_id="2026_01_PHI_SF",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-108,
        provider_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
        side="SF",
    )
    away_opening = _observation(
        game_id="2026_01_PHI_SF",
        bookmaker="pinnacle",
        line=3.5,
        american_price=-110,
        provider_timestamp_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        side="PHI",
    )
    away_closing = _observation(
        game_id="2026_01_PHI_SF",
        bookmaker="pinnacle",
        line=3.5,
        american_price=-112,
        provider_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
        side="PHI",
    )

    updated_count = attach_closing_lines(
        tmp_path,
        (opening, closing, away_opening, away_closing),
        game_id="2026_01_PHI_SF",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        home_team_id="SF",
        away_team_id="PHI",
    )

    assert updated_count == 1
    retrieved = store.all()[0]
    assert retrieved.closing_bookmaker == "pinnacle"
    assert retrieved.closing_line == -3.5
    assert retrieved.closing_american_price == -108
    assert retrieved.closing_timestamp_utc == datetime(2026, 9, 7, 19, 30, tzinfo=UTC)


def test_attach_closing_lines_skips_if_no_observations(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
        selection_side="home",
        opening_no_vig_probability=0.5,
    )
    store.persist((record,))

    updated_count = attach_closing_lines(
        tmp_path,
        (),
        game_id="2026_01_PHI_SF",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        home_team_id="SF",
        away_team_id="PHI",
    )

    assert updated_count == 0


def test_attach_closing_lines_skips_already_attached(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
        selection_side="home",
        opening_no_vig_probability=0.5,
        closing_bookmaker="pinnacle",
        closing_line=-3.5,
        closing_american_price=-108,
        closing_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
    )
    store.persist((record,))

    closing = _observation(
        game_id="2026_01_PHI_SF",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-105,
        provider_timestamp_utc=datetime(2026, 9, 7, 19, 45, tzinfo=UTC),
        side="SF",
    )

    updated_count = attach_closing_lines(
        tmp_path,
        (closing,),
        game_id="2026_01_PHI_SF",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        home_team_id="SF",
        away_team_id="PHI",
    )

    assert updated_count == 0


def test_attach_closing_lines_uses_original_non_pinnacle_book(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="draftkings",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
        selection_side="home",
        opening_no_vig_probability=0.5,
    )
    store.persist((record,))

    closing = _observation(
        game_id="2026_01_PHI_SF",
        bookmaker="draftkings",
        line=-3.5,
        american_price=-108,
        provider_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
        side="SF",
    )
    away_closing = _observation(
        game_id="2026_01_PHI_SF",
        bookmaker="draftkings",
        line=3.5,
        american_price=-112,
        provider_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
        side="PHI",
    )

    updated_count = attach_closing_lines(
        tmp_path,
        (closing, away_closing),
        game_id="2026_01_PHI_SF",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        home_team_id="SF",
        away_team_id="PHI",
    )

    assert updated_count == 1
    retrieved = store.all()[0]
    assert retrieved.closing_bookmaker == "draftkings"
