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
    compute_rolling_epa,
    compute_rolling_epa_carryover,
    consensus_moneyline_probabilities,
)
from gbsv_nfl.features.models import TeamGameStats
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.nflverse_injuries import InjuryReportRow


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


def test_carryover_epa_spans_seasons_but_never_leaks() -> None:
    stats = [
        # Prior season (2025) — end-of-year form carries into early 2026.
        TeamGameStats("g-2025-16", 2025, 16, "SEA", 0.40, -0.10),
        TeamGameStats("g-2025-17", 2025, 17, "SEA", 0.20, 0.00),
        TeamGameStats("g-2025-18", 2025, 18, "SEA", 0.30, -0.20),
        TeamGameStats("g-2026-01", 2026, 1, "SEA", 0.10, 0.10),
        # A later game that must never count for an earlier target week.
        TeamGameStats("g-2026-05", 2026, 5, "SEA", 9.00, 9.00),
    ]

    # Same-season rolling collapses to None in Week 2 (only one prior week this season).
    assert compute_rolling_epa("SEA", 2026, 2, stats, 3, "off") is None

    # Cross-season carryover produces a real prior in Week 2 from 2025 + 2026 W1.
    week2 = compute_rolling_epa_carryover("SEA", 2026, 2, stats, 10, "off", min_games=4)
    assert week2 is not None
    # Recency weighting keeps the value inside the span of the four prior games.
    assert 0.10 <= week2 <= 0.40

    # Strictly pre-event: the Week 5 blowout never contaminates a Week 2 feature.
    assert week2 < 1.0

    # Below the minimum-games floor returns None instead of a noisy single-game prior.
    sparse = [TeamGameStats("g-2026-01", 2026, 1, "SEA", 0.10, 0.10)]
    assert compute_rolling_epa_carryover("SEA", 2026, 2, sparse, 10, "off", min_games=4) is None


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
            ingested_at_utc=kickoff - timedelta(minutes=1),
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
        # Away-side spread quote (+3.0). Must NOT be averaged with the home line;
        # doing so would produce a meaningless ~0 consensus.
        OddsObservation(
            observation_id="pre-kickoff-away",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.SPREAD,
            side="New England Patriots",
            line=3.0,
            american_price=-110,
            decimal_price=1.9,
            implied_probability_raw=0.52,
            provider_timestamp_utc=kickoff - timedelta(hours=1),
            ingested_at_utc=kickoff - timedelta(minutes=1),
            is_live=False,
            raw_payload_ref="",
        ),
    ]

    weather = [
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff - timedelta(hours=2),
            ingested_at_utc=kickoff - timedelta(hours=3),
            temp=75.0,
            wind=5.0,
            precip=0.0,
            conditions="Clear",
            source_ref="",
        ),
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff + timedelta(hours=2),
            ingested_at_utc=kickoff + timedelta(minutes=1),
            temp=85.0,
            wind=15.0,
            precip=0.0,
            conditions="Clear",
            source_ref="",
        ),
    ]

    row = build_game_feature_row(record, odds, weather, [])

    # Assert consensus spread is -3.0 (pre-kickoff HOME side), not -7.0 (post-kickoff)
    # and not 0.0 (home/away lines averaged together).
    assert row.consensus_spread == -3.0

    # Assert temp is 75.0 (pre-kickoff), not 85.0 (post-kickoff)
    assert row.temp == 75.0

    # And wind is 5.0, not 15.0
    assert row.wind == 5.0
    assert row.weather_source == "virtual_crossing_forecast"
    assert row.weather_asof_utc == (kickoff - timedelta(hours=3)).isoformat()
    assert row.weather_forecast_for_utc == (kickoff - timedelta(hours=2)).isoformat()
    assert row.outdoor == 1
    assert row.roof_retractable == 0
    assert row.venue_is_unresolved == 1

    # Without weather observations the provenance is reported, not silently swapped.
    no_weather = build_game_feature_row(record, odds, [], [])
    assert no_weather.temp is None
    assert no_weather.wind is None
    assert no_weather.weather_source is None
    assert no_weather.weather_asof_utc is None


def test_feature_row_computes_moneyline_consensus_from_team_name_sides() -> None:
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
            observation_id="ml-home",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.MONEYLINE,
            side="Seattle Seahawks",
            line=None,
            american_price=-115,
            decimal_price=1.87,
            implied_probability_raw=0.5347593583,
            provider_timestamp_utc=kickoff - timedelta(hours=1),
            ingested_at_utc=kickoff - timedelta(minutes=1),
            is_live=False,
            raw_payload_ref="",
        ),
        OddsObservation(
            observation_id="ml-away",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker="draftkings",
            segment=Segment.FULL_GAME,
            market=Market.MONEYLINE,
            side="New England Patriots",
            line=None,
            american_price=105,
            decimal_price=2.05,
            implied_probability_raw=0.4878048780,
            provider_timestamp_utc=kickoff - timedelta(hours=1),
            ingested_at_utc=kickoff - timedelta(minutes=1),
            is_live=False,
            raw_payload_ref="",
        ),
    ]

    row = build_game_feature_row(record, odds, [], [])

    assert row.consensus_home_ml is not None
    assert row.consensus_away_ml is not None


def test_moneyline_consensus_does_not_cross_segments() -> None:
    timestamp = datetime(2026, 9, 10, 19, 20, tzinfo=UTC)

    def quote(segment: Segment, side: str, decimal_price: float) -> OddsObservation:
        return OddsObservation(
            observation_id=f"{segment.value}:{side}",
            game_id="game-1",
            provider="the_odds_api",
            provider_event_id="test-1",
            bookmaker="draftkings",
            segment=segment,
            market=Market.MONEYLINE,
            side=side,
            line=None,
            american_price=None,
            decimal_price=decimal_price,
            implied_probability_raw=1 / decimal_price,
            provider_timestamp_utc=timestamp,
            ingested_at_utc=timestamp,
            is_live=False,
            raw_payload_ref="",
        )

    observations = (
        quote(Segment.FULL_GAME, "Seattle Seahawks", 1.2),
        quote(Segment.FULL_GAME, "New England Patriots", 6.0),
        quote(Segment.FIRST_HALF, "Seattle Seahawks", 2.0),
        quote(Segment.FIRST_HALF, "New England Patriots", 2.0),
    )

    full_game = consensus_moneyline_probabilities(observations, "SEA", "NE")
    first_half = consensus_moneyline_probabilities(
        observations,
        "SEA",
        "NE",
        segment=Segment.FIRST_HALF,
    )

    assert full_game is not None
    assert first_half == (0.5, 0.5)
    assert full_game != first_half


def test_feature_row_adds_prior_week_injury_features() -> None:
    kickoff = datetime(2026, 9, 17, 20, 20, tzinfo=UTC)
    game = CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=2,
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
        source_gameday="2026-09-17",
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
    injuries = (
        InjuryReportRow(2026, 1, "SEA", "QB", "Out"),
        InjuryReportRow(2026, 1, "SEA", "WR", "Out"),
        InjuryReportRow(2026, 1, "NE", "RB", "Out"),
        InjuryReportRow(2026, 2, "NE", "QB", "Out"),
    )

    row = build_game_feature_row(record, [], [], [], injuries)

    assert row.home_skill_out_prior == 2
    assert row.home_qb_out_prior == 1
    assert row.away_skill_out_prior == 1
    assert row.away_qb_out_prior == 0
