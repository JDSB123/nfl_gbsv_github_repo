"""Board display quotes must use home-handicap / over-total primary sides."""

from datetime import UTC, datetime

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, OddsObservation
from gbsv_nfl.evaluation.predictions import build_prediction_cells


def _game() -> CanonicalGame:
    return CanonicalGame(
        game_id="nfl-test",
        season=2026,
        season_type="REG",
        week=5,
        scheduled_start_utc=datetime(2026, 10, 13, 0, 15, tzinfo=UTC),
        home_team_id="LAR",
        away_team_id="BUF",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 10, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 10, 1, tzinfo=UTC),
    )


def _quote(
    bookmaker: str,
    *,
    side: str,
    line: float,
    price: int,
) -> OddsObservation:
    stamp = datetime(2026, 10, 12, 18, 0, tzinfo=UTC)
    return OddsObservation(
        observation_id=f"obs-{bookmaker}-{side}-{line}",
        game_id="nfl-test",
        provider="test-provider",
        provider_event_id="event-1",
        bookmaker=bookmaker,
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side=side,
        line=line,
        american_price=price,
        decimal_price=1.91,
        implied_probability_raw=0.52,
        provider_timestamp_utc=stamp,
        ingested_at_utc=stamp,
        is_live=False,
        raw_payload_ref="raw-1",
    )


def test_spread_display_uses_home_handicap() -> None:
    cells = build_prediction_cells(
        _game(),
        (
            _quote("pinnacle", side="Los Angeles Rams", line=-3.5, price=103),
            _quote("pinnacle", side="Buffalo Bills", line=3.5, price=-114),
            _quote("draftkings", side="Los Angeles Rams", line=-3.5, price=-105),
            _quote("draftkings", side="Buffalo Bills", line=3.5, price=-115),
        ),
        as_of_utc=datetime(2026, 10, 12, 19, 0, tzinfo=UTC),
    )
    fg_spread = next(
        cell
        for cell in cells
        if cell.segment is Segment.FULL_GAME and cell.market is Market.SPREAD
    )
    assert fg_spread.line == -3.5
    assert fg_spread.sharp_line == -3.5
    assert fg_spread.american_price == 103
    assert fg_spread.decision.value == "PASS"
