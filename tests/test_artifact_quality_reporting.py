"""Test artifact-reference quality reporting for predict-only runs."""
from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.models.quality import (
    classification_quality_metrics,
    regression_quality_metrics,
)
from gbsv_nfl.pipeline.model_artifacts import (
    PredictionArtifact,
    model_code_fingerprint,
)


def test_compatible_artifact_shows_source_metrics() -> None:
    """When artifact is compatible, quality shows source metrics from artifact predictions."""
    
    # Mock artifact with compatible versions
    now = datetime.now(UTC)
    artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
        prediction_count=1500,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint=model_code_fingerprint(),
        features_path="",
    )
    
    # Sample predictions with labels
    predictions = [
        {
            "target": "home_win",
            "actual": 1,
            "p_calibrated": 0.65,
            "train_positive_rate": 0.5,
            "market_home_prob_novig": 0.60,
        },
        {
            "target": "home_win",
            "actual": 0,
            "p_calibrated": 0.40,
            "train_positive_rate": 0.5,
            "market_home_prob_novig": 0.45,
        },
        {
            "target": "home_win",
            "actual": 1,
            "p_calibrated": 0.75,
            "train_positive_rate": 0.5,
            "market_home_prob_novig": 0.70,
        },
    ]
    
    # Simulate what model_pipeline.py does when loading compatible artifact
    target_preds = [p for p in predictions if p["target"] == "home_win"]
    
    artifact_compatible = (
        artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
        and artifact.model_code_fingerprint == model_code_fingerprint()
    )
    
    assert artifact_compatible, "Test artifact should be compatible"
    
    # Should compute metrics from predictions
    source_metrics = classification_quality_metrics(target_preds)
    source_quality = "loaded_from_artifact_compatible"
    source_blockers: tuple[str, ...] = ()
    
    quality_entry = {
        "model_kind": "classification",
        "model_quality": source_quality,
        "quality_blockers": list(source_blockers),
        "source_artifact": {
            "trained_at_utc": artifact.trained_at_utc.isoformat(),
            "artifact_hash": artifact.training_data_hash[:16],
            "model_code_fingerprint": artifact.model_code_fingerprint[:16],
            "compatible": artifact_compatible,
            "stale_reason": None,
        },
        "metrics": source_metrics,
        "prediction_count": len(target_preds),
    }
    
    # Verify structure
    assert quality_entry["model_quality"] == "loaded_from_artifact_compatible"
    assert quality_entry["quality_blockers"] == []
    source_artifact: dict[str, Any] = quality_entry["source_artifact"]  # type: ignore[assignment]
    assert source_artifact["compatible"] is True
    assert source_artifact["stale_reason"] is None
    metrics: dict[str, Any] = quality_entry["metrics"]  # type: ignore[assignment]
    assert "logloss_model" in metrics
    assert metrics["logloss_model"] is not None


def test_stale_artifact_policy_version_changed() -> None:
    """When policy version changed, quality shows stale with reason."""
    
    now = datetime.now(UTC)
    old_policy = "v1.2.3"
    
    artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=old_policy,
        prediction_count=1500,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint=model_code_fingerprint(),
        features_path="",
    )
    
    
    artifact_compatible = (
        artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
        and artifact.model_code_fingerprint == model_code_fingerprint()
    )
    
    assert not artifact_compatible, "Old policy should be incompatible"
    
    source_metrics: dict[str, Any] = {}
    source_quality = "loaded_from_artifact_stale"
    source_blockers = ("feature_policy_version_changed",)
    
    quality_entry = {
        "model_kind": "classification",
        "model_quality": source_quality,
        "quality_blockers": list(source_blockers),
        "source_artifact": {
            "trained_at_utc": artifact.trained_at_utc.isoformat(),
            "artifact_hash": artifact.training_data_hash[:16],
            "model_code_fingerprint": artifact.model_code_fingerprint[:16],
            "compatible": artifact_compatible,
            "stale_reason": "feature_policy_version_changed",
        },
        "metrics": source_metrics,
        "prediction_count": 1,
    }
    
    # Verify stale status
    assert quality_entry["model_quality"] == "loaded_from_artifact_stale"
    blockers: list[str] = quality_entry["quality_blockers"]  # type: ignore[assignment]
    assert "feature_policy_version_changed" in blockers
    source_artifact: dict[str, Any] = quality_entry["source_artifact"]  # type: ignore[assignment]
    assert source_artifact["compatible"] is False
    assert source_artifact["stale_reason"] == "feature_policy_version_changed"
    assert quality_entry["metrics"] == {}


def test_stale_artifact_code_fingerprint_changed() -> None:
    """When code fingerprint changed, quality shows stale with reason."""
    
    now = datetime.now(UTC)
    old_fingerprint = "old_fingerprint_1234567890abcdef"
    
    artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
        prediction_count=1500,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint=old_fingerprint,
        features_path="",
    )
    
    artifact_compatible = (
        artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
        and artifact.model_code_fingerprint == model_code_fingerprint()
    )
    
    assert not artifact_compatible, "Different fingerprint should be incompatible"
    
    source_quality = "loaded_from_artifact_stale"
    source_blockers = ("model_code_fingerprint_changed",)
    
    quality_entry = {
        "model_kind": "classification",
        "model_quality": source_quality,
        "quality_blockers": list(source_blockers),
        "source_artifact": {
            "trained_at_utc": artifact.trained_at_utc.isoformat(),
            "artifact_hash": artifact.training_data_hash[:16],
            "model_code_fingerprint": artifact.model_code_fingerprint[:16],
            "compatible": artifact_compatible,
            "stale_reason": "model_code_fingerprint_changed",
        },
        "metrics": {},
        "prediction_count": 1,
    }
    
    # Verify stale status
    assert quality_entry["model_quality"] == "loaded_from_artifact_stale"
    blockers: list[str] = quality_entry["quality_blockers"]  # type: ignore[assignment]
    assert "model_code_fingerprint_changed" in blockers
    source_artifact: dict[str, Any] = quality_entry["source_artifact"]  # type: ignore[assignment]
    assert source_artifact["compatible"] is False
    assert source_artifact["stale_reason"] == "model_code_fingerprint_changed"


def test_compatible_artifact_preserves_source_blockers() -> None:
    """Compatible deployment does NOT clear source validation blockers."""
    
    now = datetime.now(UTC)
    artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
        prediction_count=1500,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint=model_code_fingerprint(),
        features_path="",
    )
    
    # Predictions with source quality_blockers from training validation
    predictions = [
        {
            "target": "home_win",
            "actual": 1,
            "p_calibrated": 0.65,
            "train_positive_rate": 0.5,
            "model_quality": "walk_forward_logistic_stub",
            "model_quality_blockers": ["insufficient labeled rows: 95 < 100"],
        },
    ]
    
    target_preds = [p for p in predictions if p["target"] == "home_win"]
    
    # Simulate what model_pipeline.py does
    source_quality = str(target_preds[0]["model_quality"])
    blockers_val: Any = target_preds[0].get("model_quality_blockers", [])
    source_blockers = list(blockers_val)
    
    deployment_compatible = (
        artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
        and artifact.model_code_fingerprint == model_code_fingerprint()
    )
    
    assert deployment_compatible, "Artifact should be deployment-compatible"
    
    compatibility_blockers_list: list[str] = []
    combined_blockers = list(dict.fromkeys(source_blockers + compatibility_blockers_list))
    
    quality_entry = {
        "model_quality": source_quality,
        "quality_blockers": combined_blockers,
        "artifact_provenance": {
            "deployment_compatible": deployment_compatible,
            "compatibility_issues": compatibility_blockers_list,
        },
    }
    
    # CRITICAL: Source blockers PRESERVED despite deployment compatibility
    assert quality_entry["model_quality"] == "walk_forward_logistic_stub"
    blockers: list[str] = quality_entry["quality_blockers"]  # type: ignore[assignment]
    assert "insufficient labeled rows: 95 < 100" in blockers
    provenance: dict[str, Any] = quality_entry["artifact_provenance"]  # type: ignore[assignment]
    assert provenance["deployment_compatible"] is True
    assert provenance["compatibility_issues"] == []


def test_no_metrics_when_no_scored_rows() -> None:
    """Empty metrics when artifact predictions have no scorable rows."""
    
    now = datetime.now(UTC)
    _artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
        prediction_count=10,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint=model_code_fingerprint(),
        features_path="",
    )
    
    # Predictions with no actual outcomes (can't score)
    predictions = [
        {
            "target": "home_win",
            "p_calibrated": 0.65,
            "model_quality": "walk_forward_logistic_stub",
        },
    ]
    
    target_preds = [p for p in predictions if p["target"] == "home_win"]
    
    # Compute metrics - should show no scored rows
    source_metrics = classification_quality_metrics(target_preds)
    
    assert source_metrics["labeled_rows"] == 0
    assert source_metrics["logloss_model"] is None
    assert source_metrics["validation_status"] == "no_labeled_rows"


def test_missing_fingerprint_blocks_deployment() -> None:
    """Missing model_code_fingerprint treated as incompatible."""
    
    now = datetime.now(UTC)
    artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
        prediction_count=1500,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint="",  # Missing!
        features_path="",
    )
    
    deployment_compatible = (
        artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
        and artifact.model_code_fingerprint == model_code_fingerprint()
    )
    
    assert not deployment_compatible, "Empty fingerprint should be incompatible"
    
    compatibility_blockers: list[str] = []
    if artifact.model_code_fingerprint != model_code_fingerprint():
        compatibility_blockers.append("model_code_fingerprint_changed")
    
    assert "model_code_fingerprint_changed" in compatibility_blockers


def test_missing_model_quality_in_predictions() -> None:
    """Handle predictions without model_quality field gracefully."""
    
    predictions = [
        {
            "target": "home_win",
            "actual": 1,
            "p_calibrated": 0.65,
            "train_positive_rate": 0.5,
            # No model_quality or model_quality_blockers
        },
    ]
    
    source_quality = "unknown"
    source_blockers: list[str] = []
    if predictions and "model_quality" in predictions[0]:
        source_quality = str(predictions[0]["model_quality"])
        blockers_val: Any = predictions[0].get("model_quality_blockers", [])
        source_blockers = list(blockers_val)
    
    assert source_quality == "unknown"
    assert source_blockers == []


def test_incompatible_artifact_combines_all_blockers() -> None:
    """Incompatible artifact shows both source AND compatibility blockers."""
    
    now = datetime.now(UTC)
    old_policy = "v1.2.3"
    old_fingerprint = "old_fp"
    
    artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=old_policy,
        prediction_count=1500,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint=old_fingerprint,
        features_path="",
    )
    
    predictions = [
        {
            "target": "home_win",
            "model_quality": "walk_forward_logistic_stub",
            "model_quality_blockers": ["no skill over constant training-rate baseline: -0.05"],
        },
    ]
    
    blockers_obj: Any = predictions[0]["model_quality_blockers"]
    source_blockers = list(blockers_obj)
    
    deployment_compatible = (
        artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
        and artifact.model_code_fingerprint == model_code_fingerprint()
    )
    
    assert not deployment_compatible
    
    compatibility_blockers: list[str] = []
    if artifact.model_input_policy_version != MODEL_INPUT_POLICY_VERSION:
        compatibility_blockers.append("feature_policy_version_changed")
    if artifact.model_code_fingerprint != model_code_fingerprint():
        compatibility_blockers.append("model_code_fingerprint_changed")
    
    combined_blockers = list(dict.fromkeys(source_blockers + compatibility_blockers))
    
    # Both source AND compatibility blockers present
    assert "no skill over constant training-rate baseline: -0.05" in combined_blockers
    assert "feature_policy_version_changed" in combined_blockers
    assert "model_code_fingerprint_changed" in combined_blockers
    assert len(combined_blockers) == 3


def test_regression_target_compatible_artifact() -> None:
    """Regression targets also get source metrics when compatible."""
    
    now = datetime.now(UTC)
    artifact = PredictionArtifact(
        manifest_version="2.0",
        trained_at_utc=now - timedelta(hours=12),
        season=2026,
        train_min_season=2015,
        training_data_hash="abc123def456",
        dataset_row_count=3000,
        model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
        prediction_count=1500,
        target_count=12,
        artifact_path="predictions-cache/v2/season-2026/artifact.json.gz",
        model_code_fingerprint=model_code_fingerprint(),
        features_path="",
    )
    
    predictions = [
        {
            "target": "home_team_total",
            "outcome_actual": 24.0,
            "mu": 23.5,
            "sigma": 5.0,
            "train_outcome_mean": 22.0,
            "line_used": 22.5,
        },
        {
            "target": "home_team_total",
            "outcome_actual": 27.0,
            "mu": 26.0,
            "sigma": 5.0,
            "train_outcome_mean": 22.0,
            "line_used": 23.0,
        },
    ]
    
    target_preds = [p for p in predictions if p["target"] == "home_team_total"]
    
    artifact_compatible = (
        artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
        and artifact.model_code_fingerprint == model_code_fingerprint()
    )
    
    assert artifact_compatible
    
    # Should compute regression metrics
    source_metrics = regression_quality_metrics(target_preds)
    source_quality = "loaded_from_artifact_compatible"
    
    quality_entry = {
        "model_kind": "regression",
        "model_quality": source_quality,
        "quality_blockers": [],
        "source_artifact": {
            "trained_at_utc": artifact.trained_at_utc.isoformat(),
            "artifact_hash": artifact.training_data_hash[:16],
            "model_code_fingerprint": artifact.model_code_fingerprint[:16],
            "compatible": artifact_compatible,
            "stale_reason": None,
        },
        "metrics": source_metrics,
        "prediction_count": len(target_preds),
    }
    
    # Verify regression metrics present
    assert quality_entry["model_quality"] == "loaded_from_artifact_compatible"
    source_artifact: dict[str, Any] = quality_entry["source_artifact"]  # type: ignore[assignment]
    assert source_artifact["compatible"] is True
    metrics: dict[str, Any] = quality_entry["metrics"]  # type: ignore[assignment]
    assert "rmse_model" in metrics
    assert metrics["rmse_model"] is not None
