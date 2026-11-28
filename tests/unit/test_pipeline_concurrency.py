"""Tests for pipeline timer concurrent execution and idempotency."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch

from azure.core.exceptions import ResourceNotFoundError

from gbsv_nfl.concurrency.idempotency import IdempotencyRecord, model_pipeline_key
from gbsv_nfl.pipeline.timers import (
    run_model_pipeline_with_idempotency,
)
from gbsv_nfl.settings import Settings


def _pipeline_bundle(data_dir: Path, now: datetime) -> dict[str, Any]:
    """A complete synthetic bundle lets these tests exercise real publication."""
    directory = data_dir / "pipeline" / now.date().isoformat()
    directory.mkdir(parents=True, exist_ok=True)
    payloads = {
        "features.json": [{"game_id": "test-only-game"}],
        "predictions.json": [{"game_id": "test-only-game", "target": "home_win"}],
        "model_quality.json": {"model_quality": "synthetic-test-only"},
        "pipeline_run.json": {"run_id": "test-only-run"},
    }
    for name, payload in payloads.items():
        (directory / name).write_text(json.dumps(payload), encoding="utf-8")
    return {
        "pipeline_dir": str(directory),
        "dataset_row_count": 1,
        "prediction_count": 1,
        "model_quality": "synthetic-test-only",
    }


def test_concurrent_manual_call_during_timer_returns_existing_run(tmp_path: Path) -> None:
    """A manual call after a published timer run reuses its completed result."""
    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    
    now = datetime(2026, 10, 11, 14, 30, tzinfo=UTC)
    season = 2026
    
    # Create mock container with existing idempotency record
    mock_container = MagicMock()
    mock_blob_client = MagicMock()
    mock_container.get_blob_client.return_value = mock_blob_client
    
    existing_record = IdempotencyRecord(
        key=model_pipeline_key(season, now, "manual-predict:2026:2026-10-11", 2018, 3),
        run_id="existing-run-123",
        started_utc=datetime(2026, 10, 11, 14, 25, tzinfo=UTC),
        completed_utc=datetime(2026, 10, 11, 14, 28, tzinfo=UTC),
        success=True,
        result_summary={
            "pipeline_dir": "pipeline/2026-10-11",
            "prediction_count": 150,
        },
        publication={"status": "success", "attempts": 1},
    )
    
    mock_blob_client.download_blob.return_value.readall.return_value = json.dumps(
        existing_record.to_dict()
    ).encode()
    
    # Second call should return the existing result (idempotent)
    with patch("gbsv_nfl.pipeline.timers.run_model_pipeline") as mock_pipeline:
        result = run_model_pipeline_with_idempotency(
            settings=settings,
            season=season,
            now=now,
            container=mock_container,
            window_key="manual-predict:2026:2026-10-11",
            force=False,
        )
        mock_pipeline.assert_not_called()
    
    assert result["status"] == "idempotent"
    assert result["reused_run_id"] == "existing-run-123"
    assert result["result"]["prediction_count"] == 150
    assert result["publication_status"] == "success"
    mock_container.upload_blob.assert_not_called()


def test_force_flag_bypasses_idempotency(tmp_path: Path) -> None:
    """Force flag explicitly bypasses idempotency check."""
    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    
    now = datetime(2026, 10, 11, 14, 30, tzinfo=UTC)
    season = 2026
    
    mock_container = MagicMock()
    
    # Mock run_model_pipeline to avoid actual execution
    with patch("gbsv_nfl.pipeline.timers.run_model_pipeline") as mock_pipeline:
        mock_pipeline.return_value = _pipeline_bundle(tmp_path, now)
        
        result = run_model_pipeline_with_idempotency(
            settings=settings,
            season=season,
            now=now,
            container=mock_container,
            window_key="manual-train:2026:2026-10-11",
            force=True,  # Explicit force
        )
        
        # Should execute fresh, not return cached
        assert result["status"] == "executed"
        assert result["publication_status"] == "success"
        assert "reused_run_id" not in result
        mock_pipeline.assert_called_once()
        mock_container.get_blob_client.return_value.download_blob.assert_not_called()
        assert mock_container.upload_blob.call_count == 4


def test_repeat_call_in_same_window_is_noop(tmp_path: Path) -> None:
    """Repeat call in same idempotency window returns cached result."""
    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    
    now = datetime(2026, 10, 11, 14, 30, tzinfo=UTC)
    season = 2026
    window_key = "kickoff:2026:2026-10-11-1430"
    
    mock_container = MagicMock()
    mock_container.get_blob_client.return_value.download_blob.side_effect = ResourceNotFoundError()
    
    # First call: executes
    with patch("gbsv_nfl.pipeline.timers.run_model_pipeline") as mock_pipeline:
        mock_pipeline.return_value = _pipeline_bundle(tmp_path, now)
        
        result1 = run_model_pipeline_with_idempotency(
            settings=settings,
            season=season,
            now=now,
            container=mock_container,
            window_key=window_key,
            force=False,
        )
        
        assert result1["status"] == "executed"
        assert result1["publication_status"] == "success"
        run_id_1 = result1["run_id"]
        assert mock_container.upload_blob.call_count == 4
    
        # Second call in same window: completed publication is cached locally too.
        result2 = run_model_pipeline_with_idempotency(
            settings=settings,
            season=season,
            now=now,
            container=mock_container,
            window_key=window_key,
            force=False,
        )
        mock_pipeline.assert_called_once()
        assert mock_container.upload_blob.call_count == 4
    
    assert result2["status"] == "idempotent"
    assert result2["reused_run_id"] == run_id_1
    assert result2["publication_status"] == "success"


def test_daily_window_detection_on_correct_days(tmp_path: Path) -> None:
    """Daily window detected on Mon/Thu/Sat/Sun at 3 AM."""
    from gbsv_nfl.pipeline.kickoff_windows import is_daily_pipeline_window
    
    # Monday 3:00 AM
    monday = datetime(2026, 10, 12, 3, 0, tzinfo=UTC)  # 2026-10-12 is a Monday
    assert is_daily_pipeline_window(monday) is True
    
    # Thursday 3:15 AM (within ±30 min)
    thursday = datetime(2026, 10, 15, 3, 15, tzinfo=UTC)
    assert is_daily_pipeline_window(thursday) is True
    
    # Saturday 2:45 AM (within ±30 min)
    saturday = datetime(2026, 10, 17, 2, 45, tzinfo=UTC)
    assert is_daily_pipeline_window(saturday) is True
    
    # Sunday 3:00 AM
    sunday = datetime(2026, 10, 11, 3, 0, tzinfo=UTC)
    assert is_daily_pipeline_window(sunday) is True
    
    # Tuesday 3:00 AM - NOT a window anymore
    tuesday = datetime(2026, 10, 13, 3, 0, tzinfo=UTC)
    assert is_daily_pipeline_window(tuesday) is False
    
    # Friday 3:00 AM - NOT a window
    friday = datetime(2026, 10, 16, 3, 0, tzinfo=UTC)
    assert is_daily_pipeline_window(friday) is False
    
    # Sunday 4:00 AM - outside ±30 min window
    sunday_late = datetime(2026, 10, 11, 4, 0, tzinfo=UTC)
    assert is_daily_pipeline_window(sunday_late) is False


def test_kickoff_window_groups_nearby_games(tmp_path: Path) -> None:
    """Kickoff windows group games with nearby kickoff times."""
    from gbsv_nfl.pipeline.kickoff_windows import detect_upcoming_kickoff_windows
    from gbsv_nfl.storage.raw import RawObjectStore
    
    raw_store = RawObjectStore(tmp_path)
    
    # Mock schedule with 2 games kicking off within 15 minutes
    now = datetime(2026, 10, 11, 11, 15, tzinfo=UTC)
    
    # Game 1: kickoff at 13:00 (105 min from now, within 90 min lead time? No!)
    # Let's use 12:30 and 12:45 (75 and 90 min from now)
    # Game 1: kickoff at 12:30 (75 min from now)
    # Game 2: kickoff at 12:45 (90 min from now, same rounded window)
    
    with patch.object(raw_store, "read", return_value=None), patch(
        "gbsv_nfl.pipeline.kickoff_windows.NflverseSchedules"
    ) as mock_schedules:
        mock_schedule = Mock()
        mock_schedule.records = [
            Mock(
                game=Mock(
                    game_id="2026_01_TEST_01",
                    scheduled_start_utc=datetime(2026, 10, 11, 12, 30, tzinfo=UTC),
                    status="SCHEDULED",
                )
            ),
            Mock(
                game=Mock(
                    game_id="2026_01_TEST_02",
                    scheduled_start_utc=datetime(2026, 10, 11, 12, 45, tzinfo=UTC),
                    status="SCHEDULED",
                )
            ),
        ]
        mock_schedules.return_value.fetch.return_value = mock_schedule
        
        windows = detect_upcoming_kickoff_windows(now, 2026, raw_store)
        
        # Should detect 1 window grouping both games
        assert len(windows) == 1
        assert len(windows[0].game_ids) == 2


def test_bootstrap_training_when_no_artifact_exists(tmp_path: Path) -> None:
    """If no prediction artifact exists, predict-only mode bootstraps with training."""
    from gbsv_nfl.pipeline.model_pipeline import run_model_pipeline
    
    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    
    now = datetime(2026, 10, 11, 12, 0, tzinfo=UTC)
    
    # Mock dependencies
    import pandas as pd

    with (
        patch("gbsv_nfl.pipeline.model_pipeline.NflverseSchedules"),
        patch("gbsv_nfl.pipeline.model_pipeline.create_observation_store"),
        patch(
            "gbsv_nfl.storage.blob_sync.hydrate_live_observation_store",
            return_value=True,
        ),
        patch("gbsv_nfl.pipeline.model_pipeline.check_odds_freshness", return_value=True),
        patch("gbsv_nfl.pipeline.model_pipeline.build_dataset") as mock_dataset,
        patch(
            "gbsv_nfl.pipeline.model_pipeline.predict_target_with_variant",
            return_value=[],
        ),
        patch("gbsv_nfl.pipeline.board.run_prediction_board") as mock_board,
    ):
        from gbsv_nfl.pipeline.board import BoardRunResult

        mock_board.return_value = BoardRunResult(
            run_id="test",
            model_version="pred-v1.0.0",
            season=2026,
            game_count=0,
            cell_count=0,
            quoted_cell_games=0,
            full_15_union_count=0,
            full_15_book_game_count=0,
            capture=None,
            output_dir=str(tmp_path / "predictions"),
            board_sha256="abc",
        )
        mock_df = pd.DataFrame({"season": [2026], "week": [1]})
        mock_dataset.return_value = mock_df

        # Request predict-only but no artifact exists
        result = run_model_pipeline(
            settings=settings,
            season=2026,
            now_utc=now,
            window_type="kickoff",
            train_models=False,  # Predict-only requested
        )

        # Should bootstrap with training
        assert "bootstrap" in result["pipeline_dir"]
        mock_dataset.assert_called()  # Training happened


def test_pipeline_status_endpoint_returns_last_runs(tmp_path: Path) -> None:
    """Pipeline status endpoint shows last daily and kickoff runs."""
    pipeline_dir = tmp_path / "pipeline"
    
    # Create mock pipeline runs
    daily_run_dir = pipeline_dir / "2026-10-10"
    daily_run_dir.mkdir(parents=True)
    (daily_run_dir / "pipeline_run.json").write_text(
        json.dumps(
            {
                "season": 2026,
                "window_type": "daily",
                "board_status": "ready",
                "run_completed_utc": "2026-10-10T03:15:00Z",
                "prediction_count": 150,
            }
        )
    )
    
    kickoff_run_dir = pipeline_dir / "2026-10-11"
    kickoff_run_dir.mkdir(parents=True)
    (kickoff_run_dir / "pipeline_run.json").write_text(
        json.dumps(
            {
                "season": 2026,
                "window_type": "kickoff",
                "board_status": "ready",
                "run_completed_utc": "2026-10-11T11:45:00Z",
                "prediction_count": 75,
            }
        )
    )
    
    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    
    from function_app import pipeline_status
    
    req = Mock()
    req.params = {}
    
    with patch("function_app.Settings", return_value=settings):
        response = pipeline_status(req)
        body = json.loads(response.get_body())
        
        assert body["status"] == "ok"
        assert body["last_daily_run"]["window_type"] == "daily"
        assert body["last_kickoff_run"]["window_type"] == "kickoff"
        assert body["total_run_dates"] == 2
