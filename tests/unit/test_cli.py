import json

from unittest.mock import patch, MagicMock
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, ProviderEventMapping
from gbsv_nfl.canonical.venues import VenueRoofObservation, RoofType
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gbsv_nfl.cli import app
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.settings import get_settings
from gbsv_nfl.storage.observations import ObservationStore

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    monkeypatch.delenv("VIRTUAL_CROSSING_API_KEY", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_doctor_reports_scope_without_secrets() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert '"expected_cells_per_game": 15' in result.stdout
    assert "not_configured" in result.stdout


def test_probe_without_key_is_explicitly_unavailable() -> None:
    result = runner.invoke(app, ["providers", "probe"])
    assert result.exit_code == 2
    assert "UNAVAILABLE" in result.stderr


def test_unknown_provider_is_rejected() -> None:
    result = runner.invoke(app, ["providers", "probe", "--provider", "unknown"])
    assert result.exit_code == 2


def test_coverage_report_outputs_all_cells_for_stored_quote() -> None:
    ObservationStore(Path("data")).persist(
        (
            OddsObservation(
                observation_id="test-only-observation",
                game_id="game-1",
                provider="test-provider",
                provider_event_id="event-1",
                bookmaker="test-book",
                segment=Segment.FULL_GAME,
                market=Market.MONEYLINE,
                side="Philadelphia Eagles",
                line=None,
                american_price=-110,
                decimal_price=1.91,
                implied_probability_raw=0.5235602094,
                provider_timestamp_utc=datetime(2026, 8, 14, 20, tzinfo=UTC),
                ingested_at_utc=datetime(2026, 8, 14, 20, 1, tzinfo=UTC),
                is_live=False,
                raw_payload_ref="test-only",
            ),
        )
    )
    result = runner.invoke(app, ["reports", "coverage", "--date", "2026-08-14"])

    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["report_count"] == 1
    assert report["reports"][0]["quoted_cell_count"] == 1
    assert len(report["reports"][0]["cells"]) == 15


runner = CliRunner()


def test_models_evaluate_dummy():
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "ml"])
    assert result.exit_code == 0


def test_models_evaluate_missing():
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "invalid"])
    assert result.exit_code != 0


def test_models_train():
    result = runner.invoke(app, ["models", "train", "--target", "ml", "--through-season", "2025"])
    assert result.exit_code == 0


def test_models_train_invalid():
    result = runner.invoke(
        app, ["models", "train", "--target", "invalid", "--through-season", "2025"]
    )
    assert result.exit_code != 0


def test_models_1q_out_of_scope():
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "1q"])
    assert result.exit_code == 0
    assert "out of scope" in result.stdout

def test_models_evaluate_valid():
    from typer.testing import CliRunner

    from gbsv_nfl.cli import app
    runner = CliRunner()
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "ml"])
    assert result.exit_code == 0

@patch("gbsv_nfl.providers.nflverse.NflverseSchedules")
@patch("gbsv_nfl.providers.the_odds_api.TheOddsApi")
@patch("gbsv_nfl.ingestion.odds_snapshot.capture_next_odds_snapshot")
@patch("gbsv_nfl.providers.virtual_crossing.VirtualCrossing")
@patch("gbsv_nfl.models.baseline.build_dataset")
@patch("gbsv_nfl.models.baseline.walk_forward_train_predict")
def test_pipeline_weekly_dry_run_mocked(
    mock_walk_forward,
    mock_build_dataset,
    mock_vc,
    mock_capture,
    mock_odds,
    mock_nflverse,
    monkeypatch
):
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-odds")
    monkeypatch.setenv("VIRTUAL_CROSSING_API_KEY", "test-vc")
    get_settings.cache_clear()

    import pandas as pd
    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    game1 = CanonicalGame(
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
    # Venue resolved (SEA has coordinates)
    record1 = NflverseScheduleRecord(
        game=game1,
        provider_mapping=ProviderEventMapping(provider="test", provider_event_id="test", game_id="game-1", first_seen_at_utc=kickoff, last_seen_at_utc=kickoff, method="test", confidence=1.0),
        venue_observation=VenueRoofObservation(venue_id="SEA00", source="test", source_venue_id="test", source_venue_name="test", roof=RoofType.OUTDOORS, observed_for_game_id="game-1", observed_at_utc=kickoff),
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
    
    # Venue UNRESOLVED (fake venue)
    game2 = CanonicalGame(
        game_id="game-2",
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
    record2 = NflverseScheduleRecord(
        game=game2,
        provider_mapping=ProviderEventMapping(provider="test", provider_event_id="test", game_id="game-2", first_seen_at_utc=kickoff, last_seen_at_utc=kickoff, method="test", confidence=1.0),
        venue_observation=VenueRoofObservation(venue_id="FAKE_UNRESOLVED", source="test", source_venue_id="test", source_venue_name="test", roof=RoofType.OUTDOORS, observed_for_game_id="game-2", observed_at_utc=kickoff),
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
    
    mock_ingestion = MagicMock()
    mock_ingestion.records = [record1, record2]
    mock_nflverse.return_value.fetch.return_value = mock_ingestion
    
    mock_build_dataset.return_value = pd.DataFrame()
    mock_walk_forward.return_value = [{"game_id": "game-1"}]
    
    result = runner.invoke(app, ["pipeline", "weekly-dry-run", "--season", "2026"])
    
    assert result.exit_code == 0
    assert mock_nflverse.return_value.fetch.call_count == 1
    assert mock_capture.call_count == 1
    assert mock_vc.return_value.fetch_hourly.call_count == 1  # Only game-1 was resolved
    assert mock_walk_forward.return_value[0]["model_quality"] == "walk_forward_logistic_stub"
    assert mock_walk_forward.return_value[0]["clv"] is None

