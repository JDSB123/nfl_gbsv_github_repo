"""Read-only model quality refresh from stored artifacts (no training, no paid odds).

Safe for production invocation: uses existing prediction artifacts, features, and
stored odds observations. Never calls paid providers, never trains models, never
changes staking gates. Authenticated via function key, guarded by distributed lock.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from gbsv_nfl.models.baseline import REGRESSION_TARGETS
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.models.quality import (
    classification_quality_metrics,
    regression_quality_metrics,
)
from gbsv_nfl.pipeline.model_artifacts import (
    load_latest_prediction_artifact,
    model_code_fingerprint,
)
from gbsv_nfl.settings import Settings

logger = logging.getLogger(__name__)


def refresh_model_quality_from_artifact(
    settings: Settings,
    season: int,
    now_utc: datetime,
) -> dict[str, Any]:
    """Regenerate model_quality.json from stored prediction artifact.
    
    READ-ONLY operation:
    - Loads latest prediction artifact from blob model cache
    - Recomputes deployment compatibility (fingerprints vs current deployment)
    - Preserves source quality_blockers from training validation
    - Writes pipeline/<date>/model_quality.json with current artifact_provenance
    - NO training, NO paid odds capture, NO staking policy changes
    
    Args:
        settings: Application settings
        season: NFL season
        now_utc: Current UTC time for output directory naming
        
    Returns:
        Result dictionary with quality refresh summary
        
    Raises:
        RuntimeError: If no valid prediction artifact exists
    """
    from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS
    
    # Load latest artifact (blob + local cache check)
    loaded = load_latest_prediction_artifact(
        data_dir=settings.gbsv_nfl_data_dir,
        season=season,
    )
    
    if loaded is None:
        raise RuntimeError(
            f"No prediction artifact found for season {season}; "
            "cannot refresh quality without trained model"
        )
    
    artifact, preds = loaded
    if not preds:
        raise RuntimeError("Artifact contains no predictions")
    
    # Extract unique targets from predictions
    target_columns = sorted({str(p.get("target")) for p in preds if p.get("target")})
    training_data_hash = artifact.training_data_hash
    
    # Build quality summary from artifact metadata
    # CRITICAL: Artifact compatibility (code/policy fingerprints) does NOT prove
    # held-out validation. Preserve source quality_blockers; never clear them.
    quality_by_target = {}
    for target in target_columns:
        target_preds = [p for p in preds if p.get("target") == target]
        target_preds_count = len(target_preds)
        
        # Extract source quality from first prediction (set during training)
        source_quality = "unknown"
        source_blockers: list[str] = []
        if target_preds and "model_quality" in target_preds[0]:
            source_quality = str(target_preds[0]["model_quality"])
            source_blockers = list(target_preds[0].get("model_quality_blockers", []))
        
        # Check deployment compatibility (code/policy fingerprints)
        deployment_compatible = (
            artifact.model_input_policy_version == MODEL_INPUT_POLICY_VERSION
            and artifact.model_code_fingerprint == model_code_fingerprint()
        )
        
        # Add compatibility blockers if deployment changed
        compatibility_blockers: list[str] = []
        if not deployment_compatible:
            if artifact.model_input_policy_version != MODEL_INPUT_POLICY_VERSION:
                compatibility_blockers.append("feature_policy_version_changed")
            if artifact.model_code_fingerprint != model_code_fingerprint():
                compatibility_blockers.append("model_code_fingerprint_changed")
        
        # Compute metrics from artifact predictions (if available)
        # These are NOT validation metrics - just observational stats on artifact rows
        source_metrics = {}
        if target_preds:
            if target in REGRESSION_TARGETS:
                source_metrics = regression_quality_metrics(target_preds)
            else:
                source_metrics = classification_quality_metrics(target_preds)
        
        # Combine source validation blockers + deployment compatibility blockers
        combined_blockers = list(dict.fromkeys(source_blockers + compatibility_blockers))
        
        quality_by_target[target] = {
            "model_kind": "regression" if target in REGRESSION_TARGETS else "classification",
            "model_variant": PRODUCTION_VARIANTS.get(target),
            "model_input_policy_version": artifact.model_input_policy_version,
            "model_quality": source_quality,  # Preserve training quality status
            "quality_blockers": combined_blockers,  # NEVER clear source blockers
            "artifact_provenance": {
                "trained_at_utc": artifact.trained_at_utc.isoformat(),
                "training_data_hash": artifact.training_data_hash[:16],
                "model_code_fingerprint": artifact.model_code_fingerprint[:16],
                "deployment_compatible": deployment_compatible,
                "compatibility_issues": compatibility_blockers,
            },
            "metrics": source_metrics,  # Observational only, not validation
            "prediction_count": target_preds_count,
            "source": "loaded_from_artifact",
        }
    
    # Write model_quality.json
    today_str = now_utc.strftime("%Y-%m-%d")
    out_dir = settings.gbsv_nfl_data_dir / "pipeline" / today_str
    out_dir.mkdir(parents=True, exist_ok=True)
    
    fg_quality = quality_by_target.get("home_win", {})
    model_quality_summary = str(fg_quality.get("model_quality", "unknown"))
    fg_blockers = fg_quality.get("quality_blockers", [])
    quality_blockers = (
        tuple(str(b) for b in fg_blockers) if isinstance(fg_blockers, list) else ()
    )
    
    quality_output = {
        "model_quality": model_quality_summary,
        "quality_blockers": list(quality_blockers),
        "prediction_count": len(preds),
        "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
        "target_quality": quality_by_target,
        "board_status": "ready",  # Reporting only; no live board rebuild
        "refresh_source": "artifact_only",
        "refreshed_at_utc": now_utc.isoformat(),
    }
    
    (out_dir / "model_quality.json").write_text(
        json.dumps(quality_output, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    
    home_win_quality = quality_by_target.get("home_win", {})
    assert isinstance(home_win_quality, dict)
    artifact_prov = home_win_quality.get("artifact_provenance", {})
    assert isinstance(artifact_prov, dict)
    deployment_compat = artifact_prov.get("deployment_compatible")
    
    logger.info(
        "Model quality refreshed from artifact: trained_at=%s, predictions=%d, hash=%s, "
        "deployment_compatible=%s",
        artifact.trained_at_utc.isoformat(),
        len(preds),
        training_data_hash[:16],
        deployment_compat,
    )
    
    return {
        "status": "refreshed",
        "season": season,
        "artifact_trained_at_utc": artifact.trained_at_utc.isoformat(),
        "prediction_count": len(preds),
        "training_data_hash": training_data_hash[:16],
        "model_quality": model_quality_summary,
        "quality_blockers": list(quality_blockers),
        "deployment_compatible": deployment_compat,
        "output_dir": str(out_dir),
    }
