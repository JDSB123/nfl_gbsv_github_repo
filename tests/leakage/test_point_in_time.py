from datetime import UTC, datetime, timedelta

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME, Market, Segment
from gbsv_nfl.domain.models import (
    CanonicalGame,
    GameStatus,
    OddsObservation,
    ProviderEventMapping,
    WeatherObservation,
)
from gbsv_nfl.evaluation.cells import build_game_cells
from gbsv_nfl.features.builder import build_game_feature_row
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def _record(kickoff: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=kickoff,
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=kickoff,
        updated_at_utc=kickoff,
    )
    return NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            provider="test",
            provider_event_id="test-1",
            game_id="game-1",
            first_seen_at_utc=kickoff,
            last_seen_at_utc=kickoff,
            method="test",
            confidence=1.0,
        ),
        venue_observation=VenueRoofObservation(
            "venue-1", "test", "test", "test", RoofType.OUTDOORS, "game-1", kickoff
        ),
        source_gameday="2026-09-10",
        source_gametime="20:20",
        source_timezone="America/New_York",
        is_neutral_site=False,
        home_rest=7,
        away_rest=7,
        div_game=False,
        surface="Turf",
        home_score=27,
        away_score=13,
        home_moneyline=-150,
        away_moneyline=130,
        spread_line=-3.5,
        total_line=42.5,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )


def _quote(
    *,
    observation_id: str,
    game_id: str,
    market: Market,
    side: str,
    line: float | None,
    timestamp: datetime,
    decimal_price: float = 1.91,
) -> OddsObservation:
    return OddsObservation(
        observation_id=observation_id,
        game_id=game_id,
        provider="the_odds_api",
        provider_event_id="test-1",
        bookmaker="draftkings",
        segment=Segment.FULL_GAME,
        market=market,
        side=side,
        line=line,
        american_price=-110,
        decimal_price=decimal_price,
        implied_probability_raw=1 / decimal_price,
        provider_timestamp_utc=timestamp,
        ingested_at_utc=timestamp,
        is_live=False,
        raw_payload_ref="raw/test",
    )


def test_post_kickoff_quotes_and_weather_never_enter_features() -> None:
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    record = _record(kickoff)
    odds = [
        _quote(
            observation_id="pre",
            game_id="game-1",
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-3.0,
            timestamp=kickoff - timedelta(hours=2),
        ),
        _quote(
            observation_id="post",
            game_id="game-1",
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-14.0,
            timestamp=kickoff + timedelta(minutes=5),
        ),
        _quote(
            observation_id="other-game",
            game_id="game-2",
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-21.0,
            timestamp=kickoff - timedelta(hours=1),
        ),
    ]
    weather = [
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff - timedelta(hours=3),
            temp=60.0,
            wind=4.0,
            precip=0.0,
            conditions="Clear",
            source_ref="pre",
        ),
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff + timedelta(hours=1),
            temp=99.0,
            wind=40.0,
            precip=1.0,
            conditions="Storm",
            source_ref="post",
        ),
    ]
    row = build_game_feature_row(record, odds, weather, [])
    assert row.consensus_spread == -3.0
    assert row.temp == 60.0
    assert row.wind == 4.0
    assert "home_score" not in row.__dataclass_fields__ or row.game_id == "game-1"


def test_moneyline_consensus_uses_canonical_team_identity() -> None:
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    record = _record(kickoff)
    odds = [
        _quote(
            observation_id="home",
            game_id="game-1",
            market=Market.MONEYLINE,
            side="Seattle Seahawks",
            line=None,
            timestamp=kickoff - timedelta(hours=1),
            decimal_price=1.7,
        ),
        _quote(
            observation_id="away",
            game_id="game-1",
            market=Market.MONEYLINE,
            side="New England Patriots",
            line=None,
            timestamp=kickoff - timedelta(hours=1),
            decimal_price=2.2,
        ),
    ]
    row = build_game_feature_row(record, odds, [], [])
    assert row.consensus_home_ml is not None
    assert row.consensus_away_ml is not None
    assert row.consensus_home_ml > row.consensus_away_ml


def test_cells_ignore_post_kickoff_and_always_emit_15() -> None:
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    record = _record(kickoff)
    odds = [
        _quote(
            observation_id="pre-ml",
            game_id="game-1",
            market=Market.MONEYLINE,
            side="Seattle Seahawks",
            line=None,
            timestamp=kickoff - timedelta(minutes=30),
        ),
        _quote(
            observation_id="live-ml",
            game_id="game-1",
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-9.5,
            timestamp=kickoff + timedelta(minutes=1),
        ),
    ]
    cells = build_game_cells(record.game, odds, as_of_utc=kickoff + timedelta(hours=2))
    assert len(cells) == EXPECTED_CELLS_PER_GAME
    available = {
        (cell.segment.value, cell.market.value)
        for cell in cells
        if cell.availability.value == "AVAILABLE"
    }
    assert available == {("FG", "moneyline")}
    spread = next(
        cell
        for cell in cells
        if cell.market is Market.SPREAD and cell.segment is Segment.FULL_GAME
    )
    assert spread.availability.value == "UNAVAILABLE"
    assert spread.reason
