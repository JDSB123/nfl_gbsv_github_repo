"""Tests for read-only model quality refresh from stored artifacts."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from gbsv_nfl.pipeline.model_artifacts import PredictionArtifact
from gbsv_nfl.pipeline.quality_refresh import refresh_model_quality_from_artifact
from gbsv_nfl.settings import Settings


@pytest.fixture
def mock_settings(tmp_path: Path) -> Settings:
    """Test settings with temporary data directory."""
    return Settings(gbsv_nfl_data_dir=tmp_path)


@pytest.fixture
def mock_artifact_data() -> tuple[PredictionArtifact, list[dict[str, Any]]]:
    """Mock prediction artifact with typical structure."""
    artifact = PredictionArtifact(
        manifest_version="v2",
        season=2026,
        train_min_season=2018,
        trained_at_utc=datetime(2026, 11, 7, 8, 15, tzinfo=UTC),
        training_data_hash="abc123def456",
        model_input_policy_version="pre_event_inputs_v1",
        model_code_fingerprint="fingerprint_v1",
        dataset_row_count=1500,
        prediction_count=3,
        target_count=3,
        artifact_path="predictions-cache/season-2026/predictions-20261107T081500Z.json",
    )
    predictions = [
        {
            "target": "home_win",
            "model_quality": "independent",
            "model_quality_blockers": ["no_official_starter_confirmation"],
            "y_pred": 0.55,
            "y_true": 1.0,
        },
        {
            "target": "spread_cover",
            "model_quality": "independent",
            "model_quality_blockers": [],
            "y_pred": 3.5,
            "y_true": 4.0,
        },
        {
            "target": "total_over",
            "model_quality": "independent",
            "model_quality_blockers": [],
            "y_pred": 0.52,
            "y_true": 1.0,
        },
    ]
    return artifact, predictions


def test_refresh_model_quality_writes_file(
    mock_settings: Settings,
    mock_artifact_data: tuple[PredictionArtifact, list[dict[str, Any]]],
) -> None:
    """Quality refresh writes model_quality.json with artifact provenance."""
    artifact, _ = mock_artifact_data
    with patch(
        "gbsv_nfl.pipeline.quality_refresh.load_latest_prediction_artifact",
        return_value=mock_artifact_data,
    ), patch(
        "gbsv_nfl.pipeline.quality_refresh.model_code_fingerprint",
        return_value=artifact.model_code_fingerprint,
    ):
        now = datetime(2026, 11, 8, 19, 30, tzinfo=UTC)
        result = refresh_model_quality_from_artifact(mock_settings, 2026, now)
    
    assert result["status"] == "refreshed"
    assert result["prediction_count"] == 3
    assert result["model_quality"] == "independent"
    assert "no_official_starter_confirmation" in result["quality_blockers"]
    
    quality_file = (
        mock_settings.gbsv_nfl_data_dir / "pipeline" / "2026-11-08" / "model_quality.json"
    )
    assert quality_file.exists()
    
    quality_data = json.loads(quality_file.read_text())
    assert quality_data["model_quality"] == "independent"
    assert quality_data["quality_blockers"] == ["no_official_starter_confirmation"]
    assert quality_data["prediction_count"] == 3
    assert quality_data["refresh_source"] == "artifact_only"
    assert "refreshed_at_utc" in quality_data


def test_refresh_preserves_source_quality_blockers(
    mock_settings: Settings,
    mock_artifact_data: tuple[PredictionArtifact, list[dict[str, Any]]],
) -> None:
    """Quality refresh NEVER clears source validation blockers from artifact."""
    artifact, preds = mock_artifact_data
    preds[0]["model_quality_blockers"] = [
        "no_official_starter_confirmation",
        "insufficient_oos_sample_size",
    ]
    
    with patch(
        "gbsv_nfl.pipeline.quality_refresh.load_latest_prediction_artifact",
        return_value=(artifact, preds),
    ), patch(
        "gbsv_nfl.pipeline.quality_refresh.model_code_fingerprint",
        return_value=artifact.model_code_fingerprint,
    ):
        now = datetime(2026, 11, 8, 19, 30, tzinfo=UTC)
        result = refresh_model_quality_from_artifact(mock_settings, 2026, now)
    
    # Source blockers preserved even when fingerprints match
    assert result["quality_blockers"] == [
        "no_official_starter_confirmation",
        "insufficient_oos_sample_size",
    ]
    
    quality_file = (
        mock_settings.gbsv_nfl_data_dir / "pipeline" / "2026-11-08" / "model_quality.json"
    )
    quality_data = json.loads(quality_file.read_text())
    home_win = quality_data["target_quality"]["home_win"]
    assert home_win["model_quality"] == "independent"
    assert home_win["quality_blockers"] == [
        "no_official_starter_confirmation",
        "insufficient_oos_sample_size",
    ]
    assert home_win["artifact_provenance"]["deployment_compatible"] is True


def test_refresh_detects_deployment_incompatibility(
    mock_settings: Settings,
    mock_artifact_data: tuple[PredictionArtifact, list[dict[str, Any]]],
) -> None:
    """Quality refresh adds compatibility blockers when deployment changed."""
    with patch(
        "gbsv_nfl.pipeline.quality_refresh.load_latest_prediction_artifact",
        return_value=mock_artifact_data,
    ), patch(
        "gbsv_nfl.pipeline.quality_refresh.model_code_fingerprint",
        return_value="different_fingerprint",
    ):
        now = datetime(2026, 11, 8, 19, 30, tzinfo=UTC)
        result = refresh_model_quality_from_artifact(mock_settings, 2026, now)
    
    # Source blockers + compatibility blockers
    assert "no_official_starter_confirmation" in result["quality_blockers"]
    assert "model_code_fingerprint_changed" in result["quality_blockers"]
    assert result["deployment_compatible"] is False
    
    quality_file = (
        mock_settings.gbsv_nfl_data_dir / "pipeline" / "2026-11-08" / "model_quality.json"
    )
    quality_data = json.loads(quality_file.read_text())
    home_win = quality_data["target_quality"]["home_win"]
    assert home_win["artifact_provenance"]["deployment_compatible"] is False
    assert (
        "model_code_fingerprint_changed"
        in home_win["artifact_provenance"]["compatibility_issues"]
    )


def test_refresh_fails_when_no_artifact_exists(mock_settings: Settings) -> None:
    """Quality refresh raises RuntimeError when no artifact available."""
    with patch(
        "gbsv_nfl.pipeline.quality_refresh.load_latest_prediction_artifact",
        return_value=None,
    ):
        now = datetime(2026, 11, 8, 19, 30, tzinfo=UTC)
        with pytest.raises(RuntimeError, match="No prediction artifact found"):
            refresh_model_quality_from_artifact(mock_settings, 2026, now)


def test_refresh_includes_observational_metrics(
    mock_settings: Settings,
    mock_artifact_data: tuple[PredictionArtifact, list[dict[str, Any]]],
) -> None:
    """Quality refresh computes observational metrics from artifact rows."""
    artifact, _ = mock_artifact_data
    with patch(
        "gbsv_nfl.pipeline.quality_refresh.load_latest_prediction_artifact",
        return_value=mock_artifact_data,
    ), patch(
        "gbsv_nfl.pipeline.quality_refresh.model_code_fingerprint",
        return_value=artifact.model_code_fingerprint,
    ):
        now = datetime(2026, 11, 8, 19, 30, tzinfo=UTC)
        refresh_model_quality_from_artifact(mock_settings, 2026, now)
    
    quality_file = (
        mock_settings.gbsv_nfl_data_dir / "pipeline" / "2026-11-08" / "model_quality.json"
    )
    quality_data = json.loads(quality_file.read_text())
    
    home_win = quality_data["target_quality"]["home_win"]
    assert home_win["metrics"]  # Has metrics dict
    assert home_win["prediction_count"] == 1
    assert home_win["source"] == "loaded_from_artifact"
    
    spread_cover = quality_data["target_quality"]["spread_cover"]
    assert spread_cover["metrics"]
    assert spread_cover["model_kind"] == "classification"


def test_refresh_never_calls_paid_providers(
    mock_settings: Settings,
    mock_artifact_data: tuple[PredictionArtifact, list[dict[str, Any]]],
) -> None:
    """Quality refresh must never invoke TheOddsApi or other paid providers."""
    artifact, _ = mock_artifact_data
    with patch(
        "gbsv_nfl.pipeline.quality_refresh.load_latest_prediction_artifact",
        return_value=mock_artifact_data,
    ), patch(
        "gbsv_nfl.pipeline.quality_refresh.model_code_fingerprint",
        return_value=artifact.model_code_fingerprint,
    ), patch("gbsv_nfl.providers.the_odds_api.TheOddsApi") as mock_odds_api:
        now = datetime(2026, 11, 8, 19, 30, tzinfo=UTC)
        result = refresh_model_quality_from_artifact(mock_settings, 2026, now)
    
    assert result["status"] == "refreshed"
    mock_odds_api.assert_not_called()


def test_refresh_never_trains_models(
    mock_settings: Settings,
    mock_artifact_data: tuple[PredictionArtifact, list[dict[str, Any]]],
) -> None:
    """Quality refresh must never trigger model training."""
    artifact, _ = mock_artifact_data
    with patch(
        "gbsv_nfl.pipeline.quality_refresh.load_latest_prediction_artifact",
        return_value=mock_artifact_data,
    ), patch(
        "gbsv_nfl.pipeline.quality_refresh.model_code_fingerprint",
        return_value=artifact.model_code_fingerprint,
    ), patch("gbsv_nfl.models.baseline.build_dataset") as mock_build_dataset:
        now = datetime(2026, 11, 8, 19, 30, tzinfo=UTC)
        result = refresh_model_quality_from_artifact(mock_settings, 2026, now)
    
    assert result["status"] == "refreshed"
    mock_build_dataset.assert_not_called()
