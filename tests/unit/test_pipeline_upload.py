"""Tests for pipeline artifact upload after execution."""

from pathlib import Path
from unittest.mock import patch

import pytest

from gbsv_nfl.pipeline.timers import _upload_pipeline_artifacts_after_execution
from gbsv_nfl.settings import Settings


@pytest.fixture
def mock_settings(tmp_path: Path) -> Settings:
    """Create settings with temporary data directory."""
    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    return settings


def test_upload_artifacts_on_successful_execution(mock_settings: Settings) -> None:
    """Upload should be called when execution status is 'executed'."""
    # Create pipeline directory structure
    pipeline_date = "2026-10-11"
    pipeline_dir = mock_settings.gbsv_nfl_data_dir / "pipeline" / pipeline_date
    pipeline_dir.mkdir(parents=True)

    # Write mock artifacts
    (pipeline_dir / "predictions.json").write_text('[{"pred": 1}]')
    (pipeline_dir / "model_quality.json").write_text('{"quality": "ready"}')
    (pipeline_dir / "pipeline_run.json").write_text('{"status": "complete"}')

    result = {
        "status": "executed",
        "result": {
            "pipeline_dir": str(pipeline_dir),
            "prediction_count": 48988,
        },
    }

    with patch("gbsv_nfl.pipeline.timers.publish_artifacts") as mock_publish:
        mock_publish.return_value = 3  # 3 files uploaded

        upload_status = _upload_pipeline_artifacts_after_execution(
            mock_settings,
            result,
            "kickoff",
            "kickoff:2026-10-11-18:00",
        )

        mock_publish.assert_called_once_with(
            mock_settings.gbsv_nfl_data_dir,
            only_latest_pipeline=True,
        )
        assert upload_status["status"] == "success"
        assert upload_status["uploaded_count"] == 3


def test_no_upload_when_status_not_executed(mock_settings: Settings) -> None:
    """Upload should not be called when status is 'idempotent'."""
    result = {
        "status": "idempotent",
        "reused_run_id": "existing-run",
    }

    with patch("gbsv_nfl.pipeline.timers.publish_artifacts") as mock_publish:
        _upload_pipeline_artifacts_after_execution(
            mock_settings,
            result,
            "kickoff",
            "kickoff:2026-10-11-18:00",
        )

        mock_publish.assert_not_called()


def test_upload_handles_missing_pipeline_dir(
    mock_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Upload should log error when pipeline_dir is missing from result."""
    result = {
        "status": "executed",
        "result": {
            "prediction_count": 48988,
            # pipeline_dir missing
        },
    }

    with patch("gbsv_nfl.pipeline.timers.publish_artifacts") as mock_publish:
        upload_status = _upload_pipeline_artifacts_after_execution(
            mock_settings,
            result,
            "kickoff",
            "kickoff:2026-10-11-18:00",
        )

        mock_publish.assert_not_called()
        assert "UPLOAD_FAILED: pipeline_dir missing" in caplog.text
        assert upload_status["status"] == "skipped"
        assert "missing" in upload_status["reason"]


def test_upload_handles_nonexistent_pipeline_dir(
    mock_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Upload should log error when pipeline_dir doesn't exist on disk."""
    result = {
        "status": "executed",
        "result": {
            "pipeline_dir": str(mock_settings.gbsv_nfl_data_dir / "pipeline" / "2026-99-99"),
            "prediction_count": 48988,
        },
    }

    with patch("gbsv_nfl.pipeline.timers.publish_artifacts") as mock_publish:
        upload_status = _upload_pipeline_artifacts_after_execution(
            mock_settings,
            result,
            "kickoff",
            "kickoff:2026-10-11-18:00",
        )

        mock_publish.assert_not_called()
        assert "UPLOAD_FAILED: pipeline_dir does not exist" in caplog.text
        assert upload_status["status"] == "skipped"
        assert "does not exist" in upload_status["reason"]


def test_upload_failure_logged_but_not_raised(
    mock_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Upload failure should be logged loudly but not raise exception."""
    pipeline_date = "2026-10-11"
    pipeline_dir = mock_settings.gbsv_nfl_data_dir / "pipeline" / pipeline_date
    pipeline_dir.mkdir(parents=True)
    (pipeline_dir / "predictions.json").write_text('[{"pred": 1}]')

    result = {
        "status": "executed",
        "result": {
            "pipeline_dir": str(pipeline_dir),
            "prediction_count": 48988,
        },
    }

    with patch("gbsv_nfl.pipeline.timers.publish_artifacts") as mock_publish:
        mock_publish.side_effect = RuntimeError("Blob storage unavailable")

        # Should not raise
        upload_status = _upload_pipeline_artifacts_after_execution(
            mock_settings,
            result,
            "kickoff",
            "kickoff:2026-10-11-18:00",
        )

        assert "UPLOAD_FAILED: Failed to upload pipeline artifacts" in caplog.text
        assert "Blob storage unavailable" in caplog.text
        assert upload_status["status"] == "failed"
        assert "Blob storage unavailable" in upload_status["error"]


def test_upload_daily_window(mock_settings: Settings) -> None:
    """Upload should work for daily windows."""
    pipeline_date = "2026-10-11"
    pipeline_dir = mock_settings.gbsv_nfl_data_dir / "pipeline" / pipeline_date
    pipeline_dir.mkdir(parents=True)
    (pipeline_dir / "predictions.json").write_text('[{"pred": 1}]')

    result = {
        "status": "executed",
        "result": {
            "pipeline_dir": str(pipeline_dir),
            "prediction_count": 48988,
        },
    }

    with patch("gbsv_nfl.pipeline.timers.publish_artifacts") as mock_publish:
        mock_publish.return_value = 3

        upload_status = _upload_pipeline_artifacts_after_execution(
            mock_settings,
            result,
            "daily",
            "daily:2026-10-11",
        )

        mock_publish.assert_called_once()
        assert upload_status["status"] == "success"
        assert upload_status["uploaded_count"] == 3
