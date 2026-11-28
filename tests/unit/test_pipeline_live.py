from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
from gbsv_nfl.pipeline.live import result_dict, run_live_dry_run
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.settings import Settings


def test_live_dry_run_offline_writes_fifteen_cell_artifacts(tmp_path) -> None:  # type: ignore[no-untyped-def]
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
        created_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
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
    settings = Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None)
    with patch("gbsv_nfl.pipeline.live.NflverseSchedules") as mock_schedules:
        mock_schedules.return_value.fetch.return_value = SimpleNamespace(records=(record,))
        result = run_live_dry_run(
            settings,
            2026,
            capture_limit=0,
            now_utc=datetime(2026, 8, 30, 15, tzinfo=UTC),
        )
    assert result.game_count == 1
    assert result.full_15_count == 0
    assert result.quoted_cell_games == 0
    payload = result_dict(result)
    assert payload["season"] == 2026
    out = tmp_path / "pipeline" / "2026-08-30"
    assert (out / "dashboard.html").is_file()
    assert (out / "live_cells.csv").is_file()
    assert (out / "live_cells.json").is_file()
    assert "quoted 0/15" in (out / "dashboard.html").read_text(encoding="utf-8")
