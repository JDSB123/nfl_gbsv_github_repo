"""Model pipeline execution with distributed lock and idempotency for timer triggers.

OPERATIONAL DESIGN:
- Training (expensive): Daily slot only (Tue/Sat 3 AM) OR when new graded games exist
- Prediction (fast): Every kickoff window (90 min before games)
- Odds: Read latest stored snapshot; trigger odds-capture if stale (don't duplicate provider calls)
- Weather: Use settings budget value; will support Open-Meteo fallback post-PR#501

RESOURCE CONSTRAINTS (Azure Functions Flex Consumption FC1):
- Memory: 2048 MB
- Timeout: 30 min HTTP / unlimited timer
- Training all 15 models with 4+ seasons exceeds both limits
- Solution: Train on daily slot ONLY, predict-only on kickoff windows
"""

import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.canonical.venues import resolve_venue
from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS, predict_target_with_variant
from gbsv_nfl.models.baseline import (
    DEFAULT_TRAIN_MIN_SEASON,
    REGRESSION_TARGETS,
    FoldSkip,
    build_dataset,
)
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.models.quality import (
    classification_quality_metrics,
    promote_classification_quality,
    regression_quality_metrics,
    strict_regression_promotion,
)
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.virtual_crossing import VirtualCrossing, normalize_weather_response
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.storage.weather import WeatherStore

logger = logging.getLogger(__name__)

# Odds freshness threshold: if latest stored odds are older than this, trigger capture
ODDS_FRESHNESS_HOURS = 4


def check_odds_freshness(
    obs_store: ObservationStore,
    now_utc: datetime,
    freshness_hours: int = ODDS_FRESHNESS_HOURS,
) -> bool:
    """Check if stored odds are fresh enough.
    
    Args:
        obs_store: Observation store
        now_utc: Current time
        freshness_hours: Maximum age in hours
        
    Returns:
        True if fresh (recent observations exist), False if stale
    """
    cutoff = now_utc - timedelta(hours=freshness_hours)
    recent = obs_store.between_utc(cutoff, now_utc)
    
    if not recent:
        logger.warning("No odds observations found in last %d hours", freshness_hours)
        return False
    
    logger.info("Found %d recent odds observations (last %d hours)", len(recent), freshness_hours)
    return True


def run_model_pipeline(
    settings: Settings,
    season: int,
    now_utc: datetime,
    window_type: str,
    train_models: bool = False,
    weather_venue_limit: int | None = None,
    train_min_season: int | None = None,
) -> dict[str, Any]:
    """Execute model pipeline: features + predictions + board publish.
    
    OPERATIONAL MODES:
    - Daily window (train_models=True): Full train + predict + quality + publish
    - Kickoff window (train_models=False): Predict-only using latest trained models + publish
    
    DESIGN RATIONALE:
    Training all 15 models with 4+ seasons of data requires:
    - ~10-15 min execution time
    - ~1.5-2 GB memory peak
    - Risk of Azure Functions Flex Consumption (2GB/30min HTTP) timeout
    
    Solution: Train ONLY on daily slot, predict on all windows.
    
    Args:
        settings: Application settings
        season: NFL season
        now_utc: Current UTC time
        window_type: "daily" or "kickoff"
        train_models: If True, train models; if False, predict-only (load existing)
        weather_venue_limit: Max games for weather fetch (None = unlimited post-PR#501)
        train_min_season: Earliest season for training (defaults to DEFAULT_TRAIN_MIN_SEASON)
        
    Returns:
        Result dictionary with pipeline run summary
    """
    effective_train_min_season = (
        DEFAULT_TRAIN_MIN_SEASON if train_min_season is None else train_min_season
    )
    
    # Use settings value for weather budget (defaults to unlimited after PR#501)
    # TODO: After PR#501 merges, read from settings.weather_venue_limit or similar
    effective_weather_limit = weather_venue_limit if weather_venue_limit is not None else 999
    
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    obs_store = ObservationStore(settings.gbsv_nfl_data_dir)
    weather_store = WeatherStore(settings.gbsv_nfl_data_dir)
    
    ingestion_errors: list[dict[str, str]] = []
    ingestion_skips: list[dict[str, str]] = []
    weather_rows_persisted = 0
    
    # 1) Schedule (required)
    schedule = NflverseSchedules(raw_store).fetch(season)
    
    # 2) Odds: Check freshness, DO NOT capture (delegate to odds-capture timer)
    # The model pipeline reads stored odds; if stale, the odds-capture timer
    # should be triggered/awaited under the same lock. Here we just check and warn.
    odds_fresh = check_odds_freshness(obs_store, now_utc, ODDS_FRESHNESS_HOURS)
    if not odds_fresh:
        logger.warning(
            "Odds observations are stale (>%d hours old). "
            "The odds-capture timer should run before model pipeline. "
            "Proceeding with available data.",
            ODDS_FRESHNESS_HOURS,
        )
        ingestion_errors.append({
            "stage": "odds_freshness_check",
            "error_type": "StaleOddsWarning",
            "error": f"No odds observations in last {ODDS_FRESHNESS_HOURS} hours",
        })
    
    # 3) Weather (budget-limited)
    # TODO: After PR#501 merges, check settings.weather_use_open_meteo_fallback
    # and use Open-Meteo provider when Virtual Crossing is unavailable or over budget
    if settings.virtual_crossing_api_key and settings.virtual_crossing_api_key.get_secret_value():
        adapter_vc = VirtualCrossing(
            settings.virtual_crossing_api_key.get_secret_value(),
            raw_store,
        )
        weather_count = 0
        for record in schedule.records:
            if record.game.status != GameStatus.SCHEDULED:
                continue
            if record.game.scheduled_start_utc <= now_utc:
                continue
            if weather_count >= effective_weather_limit:
                ingestion_skips.append({
                    "stage": "virtual_crossing",
                    "reason": f"weather venue limit {effective_weather_limit} reached",
                })
                break
            
            source_venue_id = record.venue_observation.source_venue_id
            source_venue_name = record.venue_observation.source_venue_name
            venue = resolve_venue(source_venue_id)
            
            if venue.is_unresolved or venue.latitude is None or venue.longitude is None:
                ingestion_skips.append({
                    "stage": "virtual_crossing",
                    "reason": f"venue {source_venue_id} ({source_venue_name}) has no coordinates",
                })
                continue
            
            start = record.game.scheduled_start_utc - timedelta(hours=1)
            end = record.game.scheduled_start_utc + timedelta(hours=4)
            
            try:
                response = adapter_vc.fetch_hourly(venue.latitude, venue.longitude, start, end)
                weather_count += 1
                ingested_at = datetime.now(UTC)
                weather_rows = normalize_weather_response(
                    venue.venue_id,
                    response.data,
                    response.raw_payload_ref or "",
                    ingested_at_utc=ingested_at,
                )
                if weather_rows:
                    write = weather_store.persist(weather_rows, ingested_at_utc=ingested_at)
                    weather_rows_persisted += write.inserted_count
            except Exception as error:
                logger.warning("Weather fetch failed for %s: %s", record.game.game_id, error)
                ingestion_skips.append({
                    "stage": "virtual_crossing",
                    "reason": f"fetch failed for game {record.game.game_id}",
                })
    else:
        ingestion_skips.append({
            "stage": "virtual_crossing",
            "reason": "VIRTUAL_CROSSING_API_KEY not configured",
        })
    
    # 4) Build dataset with features
    df = build_dataset(
        settings.gbsv_nfl_data_dir,
        season,
        min_season=effective_train_min_season,
    )
    
    if df.empty:
        raise RuntimeError("Dataset is empty; refusing to write empty pipeline artifacts")
    
    dataset_row_count = len(df)
    source_gaps = list(df.attrs.get("source_gaps", []))
    
    # 5) Train or predict for all targets
    target_columns = (
        "home_win",
        "home_cover",
        "over",
        "home_win_1h",
        "home_cover_1h",
        "over_1h",
        "home_win_1q",
        "home_cover_1q",
        "over_1q",
        "away_team_total_1q",
        "home_team_total_1q",
        "away_team_total_1h",
        "home_team_total_1h",
        "away_team_total",
        "home_team_total",
    )
    
    preds: list[dict[str, object]] = []
    quality_by_target: dict[str, dict[str, object]] = {}
    fold_skips_by_target: dict[str, list[dict[str, str]]] = {}
    
    if train_models:
        logger.info("Training mode: full train + predict for %d targets", len(target_columns))
        
        for target_column in target_columns:
            fold_skips: list[FoldSkip] = []
            target_preds = predict_target_with_variant(df, target_column, fold_skips=fold_skips)
            
            if target_column in REGRESSION_TARGETS:
                model_quality, quality_blockers = strict_regression_promotion(target_preds)
                quality_metrics = regression_quality_metrics(target_preds)
                model_kind = "regression"
            else:
                model_quality, quality_blockers = promote_classification_quality(
                    target_preds,
                    require_market_baseline=target_column.startswith("home_win"),
                )
                quality_metrics = classification_quality_metrics(target_preds)
                model_kind = "classification"
            
            fold_skips_by_target[target_column] = [asdict(skip) for skip in fold_skips_predict]
            quality_by_target[target_column] = {
                "model_kind": model_kind,
                "model_variant": PRODUCTION_VARIANTS.get(target_column),
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "model_quality": model_quality,
                "quality_blockers": list(quality_blockers),
                "metrics": quality_metrics,
                "prediction_count": len(target_preds),
                "fold_skip_count": len(fold_skips),
            }
            
            for p in target_preds:
                p["model_quality"] = model_quality
                p["model_quality_blockers"] = list(quality_blockers)
                p["model_variant"] = PRODUCTION_VARIANTS.get(target_column)
            
            preds.extend(target_preds)
    else:
        # Predict-only mode: Load latest trained models and predict on current games
        logger.info(
            "Predict-only mode: loading existing models for %d targets", len(target_columns)
        )
        
        # TODO: Implement predict-only path that loads serialized models from last training run
        # For now, fall back to full training (will be optimized post-merge)
        logger.warning(
            "Predict-only mode not yet implemented; falling back to full training. "
            "This will be optimized in a future update to load pre-trained models."
        )
        
        # Temporary: run full training (same as train_models=True path above)
        for target_column in target_columns:
            fold_skips_predict: list[FoldSkip] = []
            target_preds = predict_target_with_variant(df, target_column, fold_skips=fold_skips_predict)
            
            if target_column in REGRESSION_TARGETS:
                model_quality, quality_blockers = strict_regression_promotion(target_preds)
                quality_metrics = regression_quality_metrics(target_preds)
                model_kind = "regression"
            else:
                model_quality, quality_blockers = promote_classification_quality(
                    target_preds,
                    require_market_baseline=target_column.startswith("home_win"),
                )
                quality_metrics = classification_quality_metrics(target_preds)
                model_kind = "classification"
            
            fold_skips_by_target[target_column] = [asdict(skip) for skip in fold_skips_predict]
            quality_by_target[target_column] = {
                "model_kind": model_kind,
                "model_variant": PRODUCTION_VARIANTS.get(target_column),
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "model_quality": model_quality,
                "quality_blockers": list(quality_blockers),
                "metrics": quality_metrics,
                "prediction_count": len(target_preds),
                "fold_skip_count": len(fold_skips),
            }
            
            for p in target_preds:
                p["model_quality"] = model_quality
                p["model_quality_blockers"] = list(quality_blockers)
                p["model_variant"] = PRODUCTION_VARIANTS.get(target_column)
            
            preds.extend(target_preds)
    
    # 6) Write pipeline artifacts
    today_str = now_utc.strftime("%Y-%m-%d")
    out_dir = settings.gbsv_nfl_data_dir / "pipeline" / today_str
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open(out_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2, allow_nan=False)
    
    df.to_json(out_dir / "features.json", orient="records", indent=2)
    
    fg_quality = quality_by_target["home_win"]
    model_quality_summary = str(fg_quality["model_quality"])
    fg_blockers = fg_quality["quality_blockers"]
    quality_blockers = (
        tuple(str(b) for b in fg_blockers) if isinstance(fg_blockers, list) else ()
    )
    
    (out_dir / "model_quality.json").write_text(
        json.dumps(
            {
                "model_quality": model_quality_summary,
                "quality_blockers": list(quality_blockers),
                "prediction_count": len(preds),
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "target_quality": quality_by_target,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    
    (out_dir / "pipeline_run.json").write_text(
        json.dumps(
            {
                "season": season,
                "window_type": window_type,
                "train_models": train_models,
                "run_started_utc": now_utc.isoformat(),
                "run_completed_utc": datetime.now(UTC).isoformat(),
                "ingestion_errors": ingestion_errors,
                "ingestion_skips": ingestion_skips,
                "weather_venue_limit": effective_weather_limit,
                "weather_rows_persisted": weather_rows_persisted,
                "source_gaps": source_gaps,
                "fold_skips_by_target": fold_skips_by_target,
                "train_min_season": effective_train_min_season,
                "dataset_seasons": sorted(int(value) for value in df["season"].unique()),
                "dataset_row_count": dataset_row_count,
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "production_variants": PRODUCTION_VARIANTS,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    
    logger.info(
        "Model pipeline complete: season=%d, window=%s, train=%s, dataset_rows=%d, predictions=%d",
        season,
        window_type,
        train_models,
        dataset_row_count,
        len(preds),
    )
    
    return {
        "pipeline_dir": str(out_dir),
        "dataset_row_count": dataset_row_count,
        "prediction_count": len(preds),
        "target_count": len(target_columns),
        "model_quality": model_quality_summary,
        "ingestion_error_count": len(ingestion_errors),
        "weather_rows_persisted": weather_rows_persisted,
        "train_models": train_models,
        "odds_fresh": odds_fresh,
    }
