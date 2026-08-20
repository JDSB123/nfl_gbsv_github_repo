from unittest.mock import MagicMock, patch

from gbsv_nfl.models.baseline import build_dataset


@patch("gbsv_nfl.models.baseline.NflverseSchedules")
def test_build_dataset(mock_nflverse, tmp_path):
    from datetime import UTC, datetime

    from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
    from gbsv_nfl.domain.models import CanonicalGame, GameStatus
    from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, ProviderEventMapping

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
        spread_line=-3.0,
        total_line=45.5,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )

    # Missing score record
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
        home_moneyline=None,
        away_moneyline=None,
        spread_line=None,
        total_line=None,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )

    mock_ingestion.records = [record, record2]

    # mock_nflverse.return_value is the instance
    instance = mock_nflverse.return_value
    instance.fetch.return_value = mock_ingestion

    df = build_dataset(tmp_path, 2026)

    assert len(df) == 4
    assert df.iloc[0]["home_win"] == 1
    assert df.iloc[0]["home_cover"] == 1
    assert df.iloc[0]["over"] == 0


def test_walk_forward_empty():
    import pandas as pd

    from gbsv_nfl.models.baseline import walk_forward_train_predict

    res = walk_forward_train_predict(pd.DataFrame(), "ml")
    assert len(res) == 0


def test_train_baseline_coverage(tmp_path):
    from gbsv_nfl.models.baseline import train_baseline

    train_baseline(tmp_path / "dummy.json", "ml", 2025)


def test_train_baseline_coverage_empty(tmp_path):
    from unittest.mock import patch

    import pandas as pd

    from gbsv_nfl.models.baseline import train_baseline

    with patch("gbsv_nfl.models.baseline.build_dataset") as mock_build:
        mock_build.return_value = pd.DataFrame()
        train_baseline(tmp_path / "dummy.json", "ml", 2025)

def test_train_baseline_empty(tmp_path):
    from unittest.mock import patch

    import pandas as pd

    from gbsv_nfl.models.baseline import train_baseline
    with patch('gbsv_nfl.models.baseline.build_dataset') as mock_build:
        mock_build.return_value = pd.DataFrame()
        train_baseline(tmp_path / "dummy.json", "ml", 2025)
