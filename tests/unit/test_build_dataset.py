from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd  # type: ignore[import-untyped]
import pytest

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
from gbsv_nfl.models.baseline import build_dataset, train_baseline, walk_forward_train_predict
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


@patch("gbsv_nfl.models.baseline.NflverseInjuries")
@patch("gbsv_nfl.models.baseline.NflverseTeamWeekStats")
@patch("gbsv_nfl.models.baseline.NflverseSchedules")
@patch("gbsv_nfl.models.baseline.NflversePlayByPlay")
def test_build_dataset(
    mock_pbp: MagicMock,
    mock_nflverse: MagicMock,
    mock_stats: MagicMock,
    mock_injuries: MagicMock,
    tmp_path: Path,
) -> None:
    mock_pbp.return_value.fetch.return_value = ()
    mock_stats.return_value.fetch.return_value = ()
    mock_injuries.return_value.fetch.return_value = ()
    mock_ingestion = MagicMock()

    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    game = CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=kickoff,
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.FINAL,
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
        home_score=24,
        away_score=17,
        home_moneyline=-110,
        away_moneyline=110,
        # nflverse convention: positive = home favoured by 8.5. Home won by 7 only,
        # so the home side did NOT cover.
        spread_line=8.5,
        total_line=45.5,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )

    record2 = NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            provider="test",
            provider_event_id="test-2",
            game_id="game-2",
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
        home_moneyline=-120,
        away_moneyline=100,
        spread_line=4.5,
        total_line=44.5,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )

    mock_ingestion.records = [record, record2]
    mock_nflverse.return_value.fetch.return_value = mock_ingestion

    df = build_dataset(tmp_path, 2026, min_season=2026)

    assert len(df) == 2
    assert df.iloc[0]["home_win"] == 1
    assert df.iloc[0]["home_cover"] == 0
    assert df.iloc[0]["home_spread_handicap"] == -8.5
    assert df.iloc[0]["spread_line_convention"] == "nflverse_home_margin"
    assert df.iloc[0]["over"] == 0
    assert df.iloc[0]["market_spread_source"] == "schedule_close"
    assert df.iloc[0]["market_total"] == 45.5
    assert df.iloc[0]["market_total_source"] == "schedule_close"
    assert pd.isna(df.iloc[1]["market_spread_home_handicap"])
    assert df.iloc[1]["market_spread_source"] is None
    assert pd.isna(df.iloc[1]["market_total"])
    assert df.iloc[1]["market_ml_source"] is None
    assert df.iloc[1]["feature_as_of_utc"] == kickoff.isoformat()
    assert df.attrs["source_gaps"] == []
    assert "away_travel_miles" in df.columns
    assert "home_qb_change_prior" in df.columns
    assert "ref_games_prior" in df.columns


@patch("gbsv_nfl.models.baseline.NflverseInjuries")
@patch("gbsv_nfl.models.baseline.NflverseTeamWeekStats")
@patch("gbsv_nfl.models.baseline.NflverseSchedules")
@patch("gbsv_nfl.models.baseline.NflversePlayByPlay")
def test_build_dataset_keeps_schedule_when_stats_or_injuries_are_unavailable(
    mock_pbp: MagicMock,
    mock_nflverse: MagicMock,
    mock_stats: MagicMock,
    mock_injuries: MagicMock,
    tmp_path: Path,
) -> None:
    mock_pbp.return_value.fetch.return_value = ()
    mock_stats.return_value.fetch.side_effect = RuntimeError("stats unavailable")
    mock_injuries.return_value.fetch.side_effect = RuntimeError("injuries unavailable")
    mock_ingestion = MagicMock()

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
    mock_ingestion.records = [
        NflverseScheduleRecord(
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
    ]
    mock_nflverse.return_value.fetch.return_value = mock_ingestion

    df = build_dataset(tmp_path, 2026, min_season=2026)

    assert len(df) == 1
    assert df.iloc[0]["game_id"] == "game-1"
    assert pd.isna(df.iloc[0]["home_skill_out_prior"])
    assert pd.isna(df.iloc[0]["home_off_epa_roll_3"])


def test_walk_forward_empty() -> None:
    res = walk_forward_train_predict(pd.DataFrame(), "ml")
    assert len(res) == 0


def test_train_baseline_coverage(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="standalone training is disabled"):
        train_baseline(tmp_path / "dummy.json", "ml", 2025)


def test_train_baseline_coverage_empty(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="pipeline weekly-dry-run"):
        train_baseline(tmp_path / "dummy.json", "ml", 2025)


def test_train_baseline_empty(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="audited walk-forward artifacts"):
        train_baseline(tmp_path / "dummy.json", "ml", 2025)
