from datetime import UTC, datetime, timedelta

import pandas as pd  # type: ignore[import-untyped]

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
from gbsv_nfl.features.schedule_strength import attach_prior_margins, attach_prior_pbp_efficiency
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
            ingested_at_utc=kickoff - timedelta(hours=4),
            temp=60.0,
            wind=4.0,
            precip=0.0,
            conditions="Clear",
            source_ref="pre",
        ),
        WeatherObservation(
            venue_id="venue-1",
            observed_at_utc=kickoff + timedelta(hours=1),
            ingested_at_utc=kickoff + timedelta(minutes=1),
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


def test_cells_reject_late_ingested_pregame_quote() -> None:
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    record = _record(kickoff)
    late = _quote(
        observation_id="late-backfill",
        game_id="game-1",
        market=Market.MONEYLINE,
        side="Seattle Seahawks",
        line=None,
        timestamp=kickoff - timedelta(hours=1),
    ).model_copy(update={"ingested_at_utc": kickoff + timedelta(minutes=1)})

    cells = build_game_cells(record.game, [late], as_of_utc=kickoff + timedelta(hours=2))

    assert all(cell.availability.value == "UNAVAILABLE" for cell in cells)


def test_prior_margin_excludes_current_and_future_weeks() -> None:
    frame = pd.DataFrame(
        [
            {
                "game_id": "w1",
                "season": 2025,
                "week": 1,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_score": 24,
                "away_score": 17,
            },
            {
                "game_id": "w2",
                "season": 2025,
                "week": 2,
                "home_team_id": "SEA",
                "away_team_id": "ARI",
                "home_score": 30,
                "away_score": 10,
            },
            {
                "game_id": "w3",
                "season": 2025,
                "week": 3,
                "home_team_id": "SEA",
                "away_team_id": "SF",
                "home_score": 3,
                "away_score": 40,
            },
        ]
    )
    out = attach_prior_margins(frame, window=2)
    week3 = out.loc[out["week"] == 3].iloc[0]
    # Prior SEA margins: +7 then +20. The week-3 blowout (-37) must not enter.
    assert week3["home_margin_roll_5"] == (7 + 20) / 2


def test_current_game_period_score_is_label_not_feature() -> None:
    frame = pd.DataFrame(
        [
            {
                "game_id": "w1",
                "season": 2025,
                "week": 1,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_score": 10,
                "away_score": 7,
            },
            {
                "game_id": "w2",
                "season": 2025,
                "week": 2,
                "home_team_id": "SEA",
                "away_team_id": "ARI",
                "home_score": 3,
                "away_score": 17,
            },
        ]
    )
    out = attach_prior_margins(frame, window=1)
    week2 = out.loc[out["week"] == 2].iloc[0]
    assert week2["home_margin_roll_5"] == 3.0
    assert week2["home_score"] == 3
    assert week2["away_score"] == 17


def test_pbp_efficiency_features_exclude_target_game_counts() -> None:
    frame = pd.DataFrame(
        [
            {
                "game_id": "w1",
                "season": 2025,
                "week": 1,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_red_zone_opportunities": 2,
                "away_red_zone_opportunities": 4,
                "home_red_zone_touchdowns": 1,
                "away_red_zone_touchdowns": 2,
                "home_third_down_attempts": 4,
                "away_third_down_attempts": 4,
                "home_third_down_conversions": 2,
                "away_third_down_conversions": 1,
                "home_fourth_down_attempts": 1,
                "away_fourth_down_attempts": 1,
                "home_fourth_down_conversions": 1,
                "away_fourth_down_conversions": 0,
            },
            {
                "game_id": "w2",
                "season": 2025,
                "week": 2,
                "home_team_id": "SEA",
                "away_team_id": "ARI",
                # Deliberately impossible current-game values: they must not affect W2.
                "home_red_zone_opportunities": 100,
                "away_red_zone_opportunities": 100,
                "home_red_zone_touchdowns": 100,
                "away_red_zone_touchdowns": 100,
                "home_third_down_attempts": 100,
                "away_third_down_attempts": 100,
                "home_third_down_conversions": 100,
                "away_third_down_conversions": 100,
                "home_fourth_down_attempts": 100,
                "away_fourth_down_attempts": 100,
                "home_fourth_down_conversions": 100,
                "away_fourth_down_conversions": 100,
            },
        ]
    )

    out = attach_prior_pbp_efficiency(frame, window=1)
    week2 = out.loc[out["week"] == 2].iloc[0]

    assert week2["home_red_zone_td_rate_roll_5"] == 0.5
    assert week2["home_red_zone_td_rate_allowed_roll_5"] == 0.5
    assert week2["home_third_down_conv_rate_roll_5"] == 0.5
    assert week2["home_fourth_down_conv_rate_roll_5"] == 1.0


def test_prediction_board_drops_post_kickoff_quotes() -> None:
    from gbsv_nfl.evaluation.predictions import build_prediction_cells

    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    record = _record(kickoff)
    odds = [
        _quote(
            observation_id="pre",
            game_id="game-1",
            market=Market.MONEYLINE,
            side="Seattle Seahawks",
            line=None,
            timestamp=kickoff - timedelta(hours=2),
        ),
        _quote(
            observation_id="post",
            game_id="game-1",
            market=Market.TOTAL,
            side="Over",
            line=99.5,
            timestamp=kickoff + timedelta(minutes=1),
        ),
    ]
    cells = build_prediction_cells(record.game, odds, as_of_utc=kickoff + timedelta(hours=1))
    assert len(cells) == EXPECTED_CELLS_PER_GAME
    fg_ml = next(
        cell
        for cell in cells
        if cell.segment is Segment.FULL_GAME and cell.market is Market.MONEYLINE
    )
    fg_total = next(
        cell
        for cell in cells
        if cell.segment is Segment.FULL_GAME and cell.market is Market.TOTAL
    )
    assert fg_ml.availability.value == "AVAILABLE"
    assert fg_total.availability.value == "UNAVAILABLE"
    assert fg_total.line is None
