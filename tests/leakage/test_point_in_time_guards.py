from datetime import UTC, datetime, timedelta

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import (
    CanonicalGame,
    GameStatus,
    OddsObservation,
    ProviderEventMapping,
    WeatherObservation,
)
from gbsv_nfl.features.builder import build_game_feature_row
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def _record(kickoff: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id="game-ptit",
        season=2026,
        season_type="REG",
        week=4,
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
            provider_event_id="event-ptit",
            game_id=game.game_id,
            first_seen_at_utc=kickoff,
            last_seen_at_utc=kickoff,
            method="test",
            confidence=1.0,
        ),
        venue_observation=VenueRoofObservation(
            "venue-1", "test", "test", "test", RoofType.OUTDOORS, game.game_id, kickoff
        ),
        source_gameday="2026-09-28",
        source_gametime="20:20",
        source_timezone="America/New_York",
        is_neutral_site=False,
        home_rest=7,
        away_rest=6,
        div_game=False,
        surface="Turf",
        home_score=None,
        away_score=None,
        home_moneyline=None,
        away_moneyline=None,
        spread_line=None,
        total_line=None,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )


def test_features_use_only_pre_kickoff_odds_and_weather() -> None:
    kickoff = datetime(2026, 9, 28, 20, 20, tzinfo=UTC)
    record = _record(kickoff)

    observations = [
        OddsObservation(
            observation_id="pre",
            game_id="game-ptit",
            provider="the_odds_api",
            provider_event_id="event-ptit",
            bookmaker="book",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-2.5,
            american_price=-110,
            decimal_price=1.91,
            implied_probability_raw=0.5235602094,
            provider_timestamp_utc=kickoff - timedelta(minutes=20),
            ingested_at_utc=kickoff - timedelta(minutes=19),
            is_live=False,
            raw_payload_ref="raw/ref",
        ),
        OddsObservation(
            observation_id="post",
            game_id="game-ptit",
            provider="the_odds_api",
            provider_event_id="event-ptit",
            bookmaker="book",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-8.5,
            american_price=-110,
            decimal_price=1.91,
            implied_probability_raw=0.5235602094,
            provider_timestamp_utc=kickoff + timedelta(minutes=20),
            ingested_at_utc=kickoff + timedelta(minutes=21),
            is_live=True,
            raw_payload_ref="raw/ref",
        ),
    ]

    weather = [
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff - timedelta(minutes=30),
            ingested_at_utc=kickoff - timedelta(hours=1),
            temp=65.0,
            wind=5.0,
            precip=0.0,
            conditions="Clear",
            source_ref="raw/weather",
        ),
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff + timedelta(minutes=30),
            ingested_at_utc=kickoff + timedelta(minutes=1),
            temp=90.0,
            wind=25.0,
            precip=0.0,
            conditions="Rain",
            source_ref="raw/weather",
        ),
    ]

    row = build_game_feature_row(record, observations, weather, [])

    assert row.consensus_spread == -2.5
    assert row.temp == 65.0
    assert row.wind == 5.0


def test_features_reject_late_ingested_pre_kickoff_quote() -> None:
    """A backfilled old provider timestamp cannot enter a replay before local receipt."""
    kickoff = datetime(2026, 9, 28, 20, 20, tzinfo=UTC)
    record = _record(kickoff)
    observations = [
        OddsObservation(
            observation_id="available",
            game_id="game-ptit",
            provider="the_odds_api",
            provider_event_id="event-ptit",
            bookmaker="book",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-2.5,
            american_price=-110,
            decimal_price=1.91,
            implied_probability_raw=0.5235602094,
            provider_timestamp_utc=kickoff - timedelta(minutes=30),
            ingested_at_utc=kickoff - timedelta(minutes=29),
            is_live=False,
            raw_payload_ref="raw/available",
        ),
        OddsObservation(
            observation_id="late-backfill",
            game_id="game-ptit",
            provider="the_odds_api",
            provider_event_id="event-ptit",
            bookmaker="book",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-9.5,
            american_price=-110,
            decimal_price=1.91,
            implied_probability_raw=0.5235602094,
            provider_timestamp_utc=kickoff - timedelta(minutes=20),
            ingested_at_utc=kickoff + timedelta(minutes=1),
            is_live=False,
            raw_payload_ref="raw/late-backfill",
        ),
    ]

    row = build_game_feature_row(record, observations, [], [], as_of_utc=kickoff)

    assert row.consensus_spread == -2.5
