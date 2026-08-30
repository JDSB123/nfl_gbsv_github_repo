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
from gbsv_nfl.features.builder import (
    build_game_feature_row,
    compute_rolling_cpoe,
    compute_rolling_epa,
    quote_open_close,
)
from gbsv_nfl.features.models import TeamGameStats
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def test_compute_rolling_epa_strictly_prior_weeks() -> None:
    stats = [
        TeamGameStats("game-1", 2026, 1, "SEA", 0.5, -0.2),
        TeamGameStats("game-2", 2026, 2, "SEA", 0.1, -0.1),
        TeamGameStats("game-3", 2026, 3, "SEA", -0.5, 0.4),
        TeamGameStats("game-4", 2026, 4, "SEA", 1.0, 1.0),
    ]

    # Week 1 should have None (no prior games)
    assert compute_rolling_epa("SEA", 2026, 1, stats, 3, "off") is None

    # Week 4 looking back 3 games should average weeks 1, 2, 3
    # off: (0.5 + 0.1 - 0.5) / 3 = 0.0333...
    res = compute_rolling_epa("SEA", 2026, 4, stats, 3, "off")
    assert res is not None
    assert round(res, 4) == 0.0333

    # Week 4 looking back 5 games should be None (only 3 games exist)
    assert compute_rolling_epa("SEA", 2026, 4, stats, 5, "off") is None

    # The week itself is not included.
    # If we request week 3, it should only use weeks 1 and 2.
    # Looking back 3 games should be None (only 2 exist)
    assert compute_rolling_epa("SEA", 2026, 3, stats, 3, "off") is None


def test_rolling_epa_may_use_prior_season_not_current_week() -> None:
    stats = [
        TeamGameStats("g-a", 2025, 16, "SEA", 0.4, 0.1),
        TeamGameStats("g-b", 2025, 17, "SEA", 0.2, 0.2),
        TeamGameStats("g-c", 2025, 18, "SEA", 0.0, 0.3),
        TeamGameStats("g-now", 2026, 1, "SEA", 9.9, 9.9),
    ]
    result = compute_rolling_epa("SEA", 2026, 1, stats, 3, "off")
    assert result is not None
    assert round(result, 4) == 0.2


def test_rolling_cpoe_skips_missing_and_current_week() -> None:
    stats = [
        TeamGameStats("g-a", 2025, 1, "SEA", 0.1, 0.1, passing_cpoe=1.0),
        TeamGameStats("g-b", 2025, 2, "SEA", 0.1, 0.1, passing_cpoe=None),
        TeamGameStats("g-c", 2025, 3, "SEA", 0.1, 0.1, passing_cpoe=3.0),
        TeamGameStats("g-d", 2025, 4, "SEA", 0.1, 0.1, passing_cpoe=5.0),
        TeamGameStats("g-e", 2025, 5, "SEA", 0.1, 0.1, passing_cpoe=9.0),
        TeamGameStats("g-now", 2025, 6, "SEA", 0.1, 0.1, passing_cpoe=99.0),
    ]
    result = compute_rolling_cpoe("SEA", 2025, 6, stats, 3)
    assert result == 17.0 / 3
    assert compute_rolling_cpoe("SEA", 2025, 3, stats, 3) is None


def test_feature_row_ignores_post_kickoff_data() -> None:
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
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
    record = NflverseScheduleRecord(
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

    odds = [
        OddsObservation(
            observation_id="pre-kickoff",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-3.0,
            american_price=-110,
            decimal_price=1.9,
            implied_probability_raw=0.52,
            provider_timestamp_utc=kickoff - timedelta(hours=1),
            ingested_at_utc=kickoff,
            is_live=False,
            raw_payload_ref="",
        ),
        OddsObservation(
            observation_id="post-kickoff",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="Seattle Seahawks",
            line=-7.0,
            american_price=-110,
            decimal_price=1.9,
            implied_probability_raw=0.52,
            provider_timestamp_utc=kickoff + timedelta(hours=1),
            ingested_at_utc=kickoff,
            is_live=True,
            raw_payload_ref="",
        ),
    ]

    weather = [
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff - timedelta(hours=2),
            temp=75.0,
            wind=5.0,
            precip=0.0,
            conditions="Clear",
            source_ref="",
        ),
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff + timedelta(hours=2),
            temp=85.0,
            wind=15.0,
            precip=0.0,
            conditions="Clear",
            source_ref="",
        ),
    ]

    row = build_game_feature_row(record, odds, weather, [])

    # Assert consensus spread is -3.0 (pre-kickoff), not -7.0 (post-kickoff)
    assert row.consensus_spread == -3.0

    # Assert temp is 75.0 (pre-kickoff), not 85.0 (post-kickoff)
    assert row.temp == 75.0

    # And wind is 5.0, not 15.0
    assert row.wind == 5.0


def test_consensus_prefers_pinnacle_over_square_books() -> None:
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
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
    record = NflverseScheduleRecord(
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

    def quote(book: str, side: str, price: float, line: float) -> OddsObservation:
        return OddsObservation(
            observation_id=f"{book}-{side}",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker=book,
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side=side,
            line=line,
            american_price=-110,
            decimal_price=price,
            implied_probability_raw=1 / price,
            provider_timestamp_utc=kickoff - timedelta(hours=1),
            ingested_at_utc=kickoff,
            is_live=False,
            raw_payload_ref="",
        )

    odds = [
        quote("draftkings", "Seattle Seahawks", 1.91, -3.0),
        quote("pinnacle", "Seattle Seahawks", 1.91, -7.0),
    ]
    row = build_game_feature_row(record, odds, [], [])
    assert row.consensus_spread == -7.0


def test_open_close_uses_earliest_and_latest_pinnacle_prints() -> None:
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)

    def quote(book: str, side: str, price: float, line: float, hours: int) -> OddsObservation:
        return OddsObservation(
            observation_id=f"{book}-{side}-{hours}",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker=book,
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side=side,
            line=line,
            american_price=-110,
            decimal_price=price,
            implied_probability_raw=1 / price,
            provider_timestamp_utc=kickoff - timedelta(hours=hours),
            ingested_at_utc=kickoff,
            is_live=False,
            raw_payload_ref="",
        )

    movement = quote_open_close(
        [
            quote("pinnacle", "Seattle Seahawks", 1.91, -3.0, 72),
            quote("pinnacle", "Seattle Seahawks", 1.91, -6.5, 2),
            quote("draftkings", "Seattle Seahawks", 1.91, -10.0, 2),
        ],
        "SEA",
        "NE",
    )
    assert movement["quote_close_book"] == "pinnacle"
    assert movement["quote_open_spread"] == -3.0
    assert movement["quote_close_spread"] == -6.5
    assert movement["quote_open_ts"] != movement["quote_close_ts"]
