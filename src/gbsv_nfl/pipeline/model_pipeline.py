"""Model pipeline execution with distributed lock and idempotency for timer triggers."""

import json
import logging
from datetime import datetime
from typing import Any

from gbsv_nfl.settings import Settings

logger = logging.getLogger(__name__)


def run_model_pipeline(
    settings: Settings,
    season: int,
    now_utc: datetime,
    weather_venue_limit: int = 3,
    train_min_season: int | None = None,
) -> dict[str, Any]:
    """Execute complete model pipeline: features + injuries + predictions + board publish.
    
    This is the timer-triggered version of the CLI weekly_dry_run command.
    Runs under distributed lock and idempotency guard.
    
    Args:
        settings: Application settings
        season: NFL season
        now_utc: Current UTC time
        weather_venue_limit: Max games to fetch weather for (provider budget)
        train_min_season: Earliest season for training (defaults to constant)
        
    Returns:
        Result dictionary with pipeline run summary
    """
    # TODO: Wire complete pipeline execution from gbsv_nfl.cli.weekly_dry_run
    # This requires:
    # 1. Schedule fetch (NflverseSchedules)
    # 2. Odds capture (capture_upcoming_odds_snapshots)
    # 3. Weather fetch (VirtualCrossing with budget)
    # 4. Dataset build (build_dataset)
    # 5. Model train/predict (predict_target_with_variant for all targets)
    # 6. Quality evaluation (regression_quality_metrics, classification_quality_metrics)
    # 7. Board publish (write predictions to storage)
    
    pipeline_dir = settings.gbsv_nfl_data_dir / "pipeline" / now_utc.strftime("%Y-%m-%d")
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    
    pipeline_run = {
        "run_started_utc": now_utc.isoformat(),
        "season": season,
        "train_min_season": train_min_season,
        "weather_venue_limit": weather_venue_limit,
        "status": "placeholder_implementation",
        "note": "Real pipeline execution to be wired from CLI weekly_dry_run",
    }
    
    (pipeline_dir / "pipeline_run.json").write_text(json.dumps(pipeline_run, indent=2))
    
    logger.info(
        "Model pipeline executed (placeholder): season=%d, pipeline_dir=%s",
        season,
        pipeline_dir,
    )
    
    return {
        "pipeline_dir": str(pipeline_dir),
        "dataset_row_count": 0,
        "model_count": 0,
        "promoted_count": 0,
        "status": "placeholder",
    }
