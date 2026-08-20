with open('tests/unit/test_cli.py', 'r') as f:
    content = f.read()

test_code = """
@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
"""

# add imports
imports = """
from unittest.mock import patch, MagicMock
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, ProviderEventMapping
from gbsv_nfl.canonical.venues import VenueRoofObservation, RoofType
"""

content = content.replace("from collections.abc import Iterator", imports + "from collections.abc import Iterator")

# append test
new_test = """
@patch("gbsv_nfl.cli.NflverseSchedules")
@patch("gbsv_nfl.cli.TheOddsApi")
@patch("gbsv_nfl.cli.capture_next_odds_snapshot")
@patch("gbsv_nfl.cli.VirtualCrossing")
@patch("gbsv_nfl.cli.build_dataset")
@patch("gbsv_nfl.cli.walk_forward_train_predict")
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
        provider_mapping=ProviderEventMapping("test", "test", "game-1", kickoff, kickoff, "test", 1.0),
        venue_observation=VenueRoofObservation("SEA00", "test", "test", "test", RoofType.OUTDOORS, "game-1", kickoff),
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
        provider_mapping=ProviderEventMapping("test", "test", "game-2", kickoff, kickoff, "test", 1.0),
        venue_observation=VenueRoofObservation("FAKE_UNRESOLVED", "test", "test", "test", RoofType.OUTDOORS, "game-2", kickoff),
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

"""

content += new_test

with open('tests/unit/test_cli.py', 'w') as f:
    f.write(content)
