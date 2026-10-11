"""Prediction artifact storage for train/predict separation.

DESIGN: Instead of serializing sklearn models (complex with walk-forward cross-validation),
we serialize the complete predictions DataFrame from daily training runs. Kickoff windows
load and filter these predictions for current games only, avoiding expensive retraining.

This achieves the operational goal (avoid training on kickoff windows) while being
compatible with the existing walk-forward training architecture.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionArtifact:
    """Metadata for serialized predictions from a training run."""
    
    manifest_version: str
    trained_at_utc: datetime
    season: int
    train_min_season: int
    training_data_hash: str
    dataset_row_count: int
    model_input_policy_version: str
    prediction_count: int
    target_count: int
    artifact_path: str
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "trained_at_utc": self.trained_at_utc.isoformat(),
            "season": self.season,
            "train_min_season": self.train_min_season,
            "training_data_hash": self.training_data_hash,
            "dataset_row_count": self.dataset_row_count,
            "model_input_policy_version": self.model_input_policy_version,
            "prediction_count": self.prediction_count,
            "target_count": self.target_count,
            "artifact_path": self.artifact_path,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PredictionArtifact":
        return cls(
            manifest_version=data["manifest_version"],
            trained_at_utc=datetime.fromisoformat(data["trained_at_utc"]),
            season=data["season"],
            train_min_season=data["train_min_season"],
            training_data_hash=data["training_data_hash"],
            dataset_row_count=data["dataset_row_count"],
            model_input_policy_version=data["model_input_policy_version"],
            prediction_count=data["prediction_count"],
            target_count=data["target_count"],
            artifact_path=data["artifact_path"],
        )


def compute_training_data_hash(df: Any) -> str:
    """Compute stable hash of training dataset for cache invalidation.
    
    Uses: shape, column names, and sample of row hashes.
    """
    parts = [
        f"shape={df.shape}",
        f"columns={sorted(df.columns.tolist())}",
        f"seasons={sorted(df['season'].unique().tolist())}",
    ]
    
    # Sample row hashes (first/last 10 rows for reproducibility)
    sample_indices = list(range(min(10, len(df)))) + \
                    list(range(max(0, len(df) - 10), len(df)))
    for idx in sorted(set(sample_indices)):
        row_str = df.iloc[idx].to_json()
        parts.append(hashlib.sha256(row_str.encode()).hexdigest()[:16])
    
    combined = "|".join(parts)
    return hashlib.sha256(combined.encode()).hexdigest()[:32]


def save_prediction_artifact(
    data_dir: Path,
    season: int,
    train_min_season: int,
    dataset_row_count: int,
    training_data_hash: str,
    model_input_policy_version: str,
    predictions: list[dict[str, Any]],
    target_count: int,
    now_utc: datetime,
) -> PredictionArtifact:
    """Save trained predictions to storage with manifest.
    
    Args:
        data_dir: Base data directory
        season: Target season
        train_min_season: Earliest training season
        dataset_row_count: Number of training rows
        training_data_hash: Hash of training data
        model_input_policy_version: Feature policy version
        predictions: List of prediction dicts from training
        target_count: Number of targets trained
        now_utc: Training completion time
        
    Returns:
        PredictionArtifact with metadata
    """
    artifacts_dir = data_dir / "predictions-cache" / f"season-{season}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp_str = now_utc.strftime("%Y%m%dT%H%M%SZ")
    artifact_filename = f"predictions-{timestamp_str}.json"
    artifact_path = artifacts_dir / artifact_filename
    
    with open(artifact_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, allow_nan=False)
    
    artifact = PredictionArtifact(
        manifest_version="1.0",
        trained_at_utc=now_utc,
        season=season,
        train_min_season=train_min_season,
        training_data_hash=training_data_hash,
        dataset_row_count=dataset_row_count,
        model_input_policy_version=model_input_policy_version,
        prediction_count=len(predictions),
        target_count=target_count,
        artifact_path=str(artifact_path.relative_to(data_dir)),
    )
    
    manifest_path = artifacts_dir / f"manifest-{timestamp_str}.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(artifact.to_dict(), f, indent=2)
    
    # Also write as "latest" for easy lookup
    latest_manifest_path = artifacts_dir / "manifest-latest.json"
    with open(latest_manifest_path, "w", encoding="utf-8") as f:
        json.dump(artifact.to_dict(), f, indent=2)
    
    logger.info(
        "Saved prediction artifact: predictions=%d, targets=%d, manifest=%s, hash=%s",
        len(predictions),
        target_count,
        manifest_path.name,
        training_data_hash[:16],
    )
    
    return artifact


def load_latest_prediction_artifact(
    data_dir: Path,
    season: int,
) -> tuple[PredictionArtifact, list[dict[str, Any]]] | None:
    """Load the latest prediction artifact for a season.
    
    Args:
        data_dir: Base data directory
        season: Target season
        
    Returns:
        (PredictionArtifact, predictions_list) if found, None otherwise
    """
    manifest_path = data_dir / "predictions-cache" / f"season-{season}" / "manifest-latest.json"
    
    if not manifest_path.exists():
        logger.warning("No prediction artifact manifest found: %s", manifest_path)
        return None
    
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest_data = json.load(f)
        
        artifact = PredictionArtifact.from_dict(manifest_data)
        
        artifact_path = data_dir / artifact.artifact_path
        if not artifact_path.exists():
            logger.error("Prediction artifact file missing: %s", artifact_path)
            return None
        
        with open(artifact_path, encoding="utf-8") as f:
            predictions = json.load(f)
        
        logger.info(
            "Loaded prediction artifact: season=%d, trained_at=%s, predictions=%d, hash=%s",
            artifact.season,
            artifact.trained_at_utc.isoformat(),
            len(predictions),
            artifact.training_data_hash[:16],
        )
        return (artifact, predictions)
        
    except Exception as error:
        logger.exception("Failed to load prediction artifact from %s: %s", manifest_path, error)
        return None
