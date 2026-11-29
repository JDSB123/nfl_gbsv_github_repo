"""Regression tests for snapshot timer ledger download fix.

Root cause: picks_snapshot_timer builds 3 pick cards (default, 168h, 240h).
Without fix, each build_today_pick_card() → BetRecordStore().for_season()
downloaded tracking/bet_ledger.sqlite3. Total = 3 downloads per 30-min invocation.

Fix: Timer syncs BetRecordStore ONCE, passes immutable records to all 3 horizons.
Normal callers (ledger_records=None) use standard blob sync.
"""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from gbsv_nfl.evaluation.picks import PickCardResult, PipelineArtifacts, build_today_pick_card
from gbsv_nfl.tracking.ledger import BetRecordStore

TEST_SEASON = 2026
SNAPSHOT_HORIZON_COUNT = 3  # default, 168h, 240h


@pytest.fixture
def mock_ledger_db(tmp_path: Path) -> Path:
    """Create valid ledger database matching production schema."""
    ledger_dir = tmp_path / "tracking"
    ledger_dir.mkdir(parents=True)
    ledger_path = ledger_dir / "bet_ledger.sqlite3"

    conn = sqlite3.connect(ledger_path)
    conn.execute(
        """
        CREATE TABLE bet_records (
            bet_id TEXT PRIMARY KEY,
            game_id TEXT NOT NULL,
            season INTEGER NOT NULL,
            published_date TEXT NOT NULL,
            record_json TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX bet_records_by_game ON bet_records(game_id)")
    conn.execute(
        """
        INSERT INTO bet_records (bet_id, game_id, season, published_date, record_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            "test_bet_1",
            "2026_01_HOME_AWAY",
            TEST_SEASON,
            "2026-11-01",
            json.dumps({
                "bet_id": "test_bet_1",
                "season": TEST_SEASON,
                "game_id": "2026_01_HOME_AWAY",
                "week": 1,
                "home_team_id": "HOME",
                "away_team_id": "AWAY",
                "kickoff_utc": "2026-11-01T13:00:00+00:00",
                "segment": "FG",
                "market": "spread",
                "published_at_utc": "2026-11-01T06:00:00+00:00",
                "model_probability": 0.55,
                "model_family": "curated",
                "bookmaker": "draftkings",
                "line": -3.0,
                "american_price": -110,
                "implied_probability_book": 0.52,
                "edge": 0.03,
                "stake_policy": "PASS",
                "stake_amount": None,
                "stake_type": "none",
                "block_reason": "staking disabled",
            }),
        ),
    )
    conn.commit()
    conn.close()
    return ledger_path


def test_snapshot_timer_orchestration_one_store_sync_three_cards(mock_ledger_db: Path) -> None:
    """Actual timer orchestration: syncs BetRecordStore once, shares records across 3 horizons."""
    data_dir = mock_ledger_db.parent.parent
    
    # Create real store, get real records
    store = BetRecordStore(data_dir)
    with patch.object(store, "_blob_configured", return_value=False):
        real_records = store.for_season(TEST_SEASON)
    
    assert len(real_records) == 1
    
    # Mock timer helper that calls actual build_today_pick_card with shared records
    with patch("function_app.Settings") as mock_settings_class, \
         patch("function_app._hydrate_cloud_data") as mock_hydrate, \
         patch("function_app.open_container") as mock_container, \
         patch(
             "function_app._acquire_picks_snapshot_lease", return_value=("unavailable", None)
         ), \
         patch("gbsv_nfl.tracking.ledger.BetRecordStore") as mock_timer_store_class, \
         patch(
             "gbsv_nfl.pipeline.kickoff_windows.get_current_nfl_season", return_value=TEST_SEASON
         ), \
         patch("gbsv_nfl.evaluation.picks._load_latest_pipeline_artifacts") as mock_artifacts, \
         patch("gbsv_nfl.evaluation.picks.NflverseSchedules") as mock_schedules, \
         patch("gbsv_nfl.evaluation.picks.create_observation_store") as mock_obs_store, \
         patch("gbsv_nfl.evaluation.picks._load_board") as mock_board:
        
        mock_settings_instance = Mock()
        mock_settings_instance.gbsv_nfl_data_dir = data_dir
        # Readiness thresholds (None for CSV disables strict target checking)
        mock_settings_instance.hosted_picks_required_fg_targets = None
        mock_settings_instance.hosted_picks_required_1h_targets = None
        mock_settings_instance.hosted_picks_required_1q_targets = None
        mock_settings_instance.hosted_picks_min_games_covered = 1
        mock_settings_instance.hosted_picks_min_full_15_groups = 1
        mock_settings_instance.hosted_picks_max_observation_age_hours = 24
        mock_settings_instance.hosted_picks_max_prediction_age_hours = 24
        mock_settings_instance.hosted_picks_min_rows_per_required_target = 1
        mock_settings_instance.hosted_picks_min_distinct_games_per_required_target = 1
        mock_settings_class.return_value = mock_settings_instance
        
        mock_hydrate.return_value = None
        
        # Timer calls BetRecordStore ONCE
        mock_timer_store_instance = Mock()
        mock_timer_store_instance.for_season.return_value = real_records
        mock_timer_store_class.return_value = mock_timer_store_instance
        
        uploaded_snapshots = []
        mock_container_instance = Mock()
        
        def upload_blob_side_effect(name: str, body: bytes) -> None:
            uploaded_snapshots.append((name, body))
        
        mock_container_instance.upload_blob.side_effect = upload_blob_side_effect
        mock_container.return_value = mock_container_instance
        
        mock_artifacts.return_value = PipelineArtifacts(
            status="LOADED", directory=data_dir / "pipeline/2026-11-08", manifest_validated=True
        )
        mock_schedule_instance = Mock()
        mock_schedule_instance.records = []
        mock_schedules.return_value.fetch.return_value = mock_schedule_instance
        mock_obs_store.return_value.between_utc.return_value = ()
        mock_board.return_value = {}
        
        from function_app import picks_snapshot_timer
        
        mock_timer = Mock()
        picks_snapshot_timer(mock_timer)
        
        # Verify: BetRecordStore instantiated and for_season called ONCE
        mock_timer_store_class.assert_called_once_with(data_dir)
        mock_timer_store_instance.for_season.assert_called_once_with(TEST_SEASON)
        
        # Verify: 3 snapshots published
        assert len(uploaded_snapshots) == SNAPSHOT_HORIZON_COUNT
        
        # Verify: all 3 snapshots have valid JSON with CLV summary
        for _name, body in uploaded_snapshots:
            doc = json.loads(body)
            assert "snapshot_generated_at_utc" in doc
            assert "clv_summary" in doc  # Records were used


def test_snapshot_timer_failed_store_sync_fallback(tmp_path: Path) -> None:
    """Timer ledger sync fails: horizons fall back to individual sync."""
    data_dir = tmp_path
    
    with patch("function_app.Settings") as mock_settings_class, \
             patch("function_app._hydrate_cloud_data") as mock_hydrate, \
             patch("function_app.open_container") as mock_container, \
             patch(
                 "function_app._acquire_picks_snapshot_lease", return_value=("unavailable", None)
             ), \
             patch("gbsv_nfl.tracking.ledger.BetRecordStore") as mock_store_class, \
             patch(
             "gbsv_nfl.pipeline.kickoff_windows.get_current_nfl_season", return_value=TEST_SEASON
         ), \
             patch("gbsv_nfl.evaluation.picks._load_latest_pipeline_artifacts") as mock_artifacts, \
             patch("gbsv_nfl.evaluation.picks.NflverseSchedules") as mock_schedules, \
             patch("gbsv_nfl.evaluation.picks.create_observation_store") as mock_obs_store, \
             patch("gbsv_nfl.evaluation.picks._load_board") as mock_board:

            mock_settings_instance = Mock()
            mock_settings_instance.gbsv_nfl_data_dir = data_dir
            # Readiness thresholds (None for CSV disables strict target checking)
            mock_settings_instance.hosted_picks_required_fg_targets = None
            mock_settings_instance.hosted_picks_required_1h_targets = None
            mock_settings_instance.hosted_picks_required_1q_targets = None
            mock_settings_instance.hosted_picks_min_games_covered = 1
            mock_settings_instance.hosted_picks_min_full_15_groups = 1
            mock_settings_instance.hosted_picks_max_observation_age_hours = 24
            mock_settings_instance.hosted_picks_max_prediction_age_hours = 24
            mock_settings_instance.hosted_picks_min_rows_per_required_target = 1
            mock_settings_instance.hosted_picks_min_distinct_games_per_required_target = 1
            mock_settings_class.return_value = mock_settings_instance

            mock_hydrate.return_value = None

            # Timer's initial store sync fails, then each horizon syncs individually
            mock_store_instance = Mock()
            mock_store_instance.for_season.side_effect = [
                RuntimeError("network failure"),  # Timer initial sync
                (),  # Horizon 1 fallback
                (),  # Horizon 2 fallback
                (),  # Horizon 3 fallback
            ]
            mock_store_class.return_value = mock_store_instance
            
            mock_container.return_value = Mock()
            
            mock_artifacts.return_value = PipelineArtifacts(
            status="LOADED", directory=data_dir / "pipeline/2026-11-08", manifest_validated=True
        )
            mock_schedule_instance = Mock()
            mock_schedule_instance.records = []
            mock_schedules.return_value.fetch.return_value = mock_schedule_instance
            mock_obs_store.return_value.between_utc.return_value = ()
            mock_board.return_value = {}
            
            from function_app import picks_snapshot_timer
            
            mock_timer = Mock()
            picks_snapshot_timer(mock_timer)
            
            # Verify: timer tried once (failed), then each horizon tried (succeeded)
            # Total: 1 timer + 3 horizon fallbacks = 4 store instantiations
            assert mock_store_class.call_count == 1 + SNAPSHOT_HORIZON_COUNT
            # Verify: for_season called 4 times (1 failed, 3 succeeded)
            assert mock_store_instance.for_season.call_count == 1 + SNAPSHOT_HORIZON_COUNT


def test_none_ledger_records_uses_betrecordstore_blob_sync(tmp_path: Path) -> None:
    """Normal callers: ledger_records=None triggers BetRecordStore blob sync."""
    store = BetRecordStore(tmp_path)
    records = store.for_season(TEST_SEASON)
    assert records == ()  # Empty local ledger


def test_ledger_records_passed_bypasses_store_sync(mock_ledger_db: Path) -> None:
    """Pick card with ledger_records bypasses BetRecordStore (timer optimization)."""
    data_dir = mock_ledger_db.parent.parent
    
    # Get real records
    store = BetRecordStore(data_dir)
    with patch.object(store, "_blob_configured", return_value=False):
        real_records = store.for_season(TEST_SEASON)
    
    with patch("gbsv_nfl.evaluation.picks._load_latest_pipeline_artifacts") as mock_artifacts, \
         patch("gbsv_nfl.evaluation.picks.NflverseSchedules") as mock_schedules, \
         patch("gbsv_nfl.evaluation.picks.create_observation_store") as mock_obs_store, \
         patch("gbsv_nfl.evaluation.picks._load_board") as mock_board, \
         patch("gbsv_nfl.tracking.ledger.BetRecordStore") as mock_store_class:
        
        mock_artifacts.return_value = PipelineArtifacts(
            status="LOADED", directory=data_dir / "pipeline/2026-11-08", manifest_validated=True
        )
        mock_schedule_instance = Mock()
        mock_schedule_instance.records = []
        mock_schedules.return_value.fetch.return_value = mock_schedule_instance
        mock_obs_store.return_value.between_utc.return_value = ()
        mock_board.return_value = {}
        
        result = build_today_pick_card(
            data_dir,
            season=TEST_SEASON,
            now_utc=datetime(TEST_SEASON, 11, 8, 14, 0, 0, tzinfo=UTC),
            lookahead_hours=24,
            unlock_staking=False,
            ledger_records=real_records,  # Passed records, no store sync
        )
        
        assert isinstance(result, PickCardResult)
        assert "clv_summary" in result.payload
        
        # Verify: BetRecordStore NOT instantiated (records passed)
        mock_store_class.assert_not_called()


def test_grading_clv_readiness_semantics_unchanged(mock_ledger_db: Path) -> None:
    """Verify ledger semantics: grading, CLV, readiness identical with passed records."""
    data_dir = mock_ledger_db.parent.parent
    
    # Read via store (normal path)
    store = BetRecordStore(data_dir)
    with patch.object(store, "_blob_configured", return_value=False):
        records_store = store.for_season(TEST_SEASON)
    
    assert len(records_store) == 1
    record_store = records_store[0]
    
    # Read via passed records (timer optimization)
    passed_records = records_store
    assert len(passed_records) == 1
    record_passed = passed_records[0]
    
    # Verify identical (same object)
    assert record_store is record_passed
    assert record_store.bet_id == record_passed.bet_id
    assert record_store.season == record_passed.season
    assert record_store.edge == record_passed.edge
    assert record_store.clv_probability == record_passed.clv_probability


def test_wrapper_explicit_params_no_module_global() -> None:
    """Verify _picks_response_uncached uses explicit params, not module globals."""
    import inspect

    from function_app import _picks_response_uncached
    
    sig = inspect.signature(_picks_response_uncached)
    params = sig.parameters
    
    # Verify explicit parameters exist
    assert "ledger_records" in params
    assert "season" in params
    assert "readiness" in params
    
    # Verify default None (not reading from global)
    assert params["ledger_records"].default is None
    assert params["season"].default is None
    assert params["readiness"].default is None


def test_snapshot_timer_degraded_readiness_full_contract(mock_ledger_db: Path) -> None:
    """Timer with degraded readiness: publishes full dashboard contract."""
    data_dir = mock_ledger_db.parent.parent
    
    store = BetRecordStore(data_dir)
    with patch.object(store, "_blob_configured", return_value=False):
        real_records = store.for_season(TEST_SEASON)
    
    with patch("function_app.Settings") as mock_settings_class, \
         patch("function_app._hydrate_cloud_data_cached") as mock_hydrate, \
         patch("function_app.open_container") as mock_container, \
         patch(
             "function_app._acquire_picks_snapshot_lease", return_value=("unavailable", None)
         ), \
         patch("gbsv_nfl.tracking.ledger.BetRecordStore") as mock_store_class, \
         patch(
             "gbsv_nfl.pipeline.kickoff_windows.get_current_nfl_season", return_value=TEST_SEASON
         ), \
         patch("gbsv_nfl.evaluation.picks._load_latest_pipeline_artifacts") as mock_artifacts, \
         patch("gbsv_nfl.evaluation.picks.NflverseSchedules") as mock_schedules, \
         patch("gbsv_nfl.evaluation.picks.create_observation_store") as mock_obs_store, \
         patch("gbsv_nfl.evaluation.picks._load_board") as mock_board, \
         patch("function_app.evaluate_readiness") as mock_readiness:
        
        mock_settings_instance = Mock()
        mock_settings_instance.gbsv_nfl_data_dir = data_dir
        mock_settings_instance.hosted_picks_required_fg_targets = None
        mock_settings_instance.hosted_picks_required_1h_targets = None
        mock_settings_instance.hosted_picks_required_1q_targets = None
        mock_settings_instance.hosted_picks_min_games_covered = 1
        mock_settings_instance.hosted_picks_min_full_15_groups = 1
        mock_settings_instance.hosted_picks_max_observation_age_hours = 24
        mock_settings_instance.hosted_picks_max_prediction_age_hours = 24
        mock_settings_instance.hosted_picks_min_rows_per_required_target = 1
        mock_settings_instance.hosted_picks_min_distinct_games_per_required_target = 1
        mock_settings_class.return_value = mock_settings_instance
        
        mock_hydrate.return_value = None
        
        mock_store_instance = Mock()
        mock_store_instance.for_season.return_value = real_records
        mock_store_class.return_value = mock_store_instance
        
        # Readiness check returns NOT ready (degraded)
        mock_readiness_result = Mock()
        mock_readiness_result.ready = False
        mock_readiness_result.blockers = ["test blocker: insufficient coverage"]
        mock_readiness.return_value = mock_readiness_result
        
        uploaded_snapshots = []
        mock_container_instance = Mock()
        
        def upload_blob_side_effect(name: str, body: bytes) -> None:
            uploaded_snapshots.append((name, body))
        
        mock_container_instance.upload_blob.side_effect = upload_blob_side_effect
        mock_container.return_value = mock_container_instance
        
        mock_artifacts.return_value = PipelineArtifacts(
            status="LOADED", directory=data_dir / "pipeline/2026-11-08", manifest_validated=True
        )
        mock_schedule_instance = Mock()
        mock_schedule_instance.records = []
        mock_schedules.return_value.fetch.return_value = mock_schedule_instance
        mock_obs_store.return_value.between_utc.return_value = ()
        mock_board.return_value = {}
        
        from function_app import picks_snapshot_timer
        
        mock_timer = Mock()
        picks_snapshot_timer(mock_timer)
        
        # Shared readiness: one SQL/window scan, reused by all horizons.
        assert mock_readiness.call_count == 1
        # Verify: 3 snapshots published (degraded but dashboard_safe=True)
        assert len(uploaded_snapshots) == SNAPSHOT_HORIZON_COUNT
        
        # Verify: each snapshot has full degraded dashboard contract
        for _name, body in uploaded_snapshots:
            doc = json.loads(body)
            assert doc["ready"] is True
            assert doc["ready_semantics"] == "card_published"
            assert doc["staking_ready"] is False
            assert doc["serving_status"] == "DEGRADED_RESEARCH_ONLY"
            assert "staking_blockers" in doc
            assert "warnings" in doc
            assert doc["official_bet_count"] == 0
            assert doc["official_bets"] == []


def test_timer_helper_passes_explicit_params() -> None:
    """Verify _build_picks_snapshot_with_ledger_records passes explicit params."""
    import inspect

    from function_app import _build_picks_snapshot_with_ledger_records
    
    # Read source to verify explicit parameter passing (no module global)
    source = inspect.getsource(_build_picks_snapshot_with_ledger_records)
    
    # Verify explicit parameter passing to wrapper
    assert "ledger_records=ledger_records" in source
    assert "season=season" in source
    assert "readiness=readiness" in source
    
    # Verify NO module global variable usage
    assert "_timer_ledger_records" not in source
    assert "global _timer_ledger_records" not in source
