"""Model pipeline execution with distributed lock and idempotency for timer triggers.

OPERATIONAL DESIGN:
- Training (expensive): Daily slot only (Tue/Sat 3 AM)
  - Trains all 15 models
  - Saves predictions artifact for reuse
- Prediction (fast): Kickoff windows (90 min before games)
  - Loads prediction artifact from last daily run
  - Filters to current games only
  - Fails closed if no valid artifact exists
- Odds: Hydrate live store from blob, then read latest snapshot;
  mark degraded if stale (don't duplicate provider calls)
- Board: Rebuild predictions/latest.json after each successful run
  (capture_limit=0)
- Weather: Read from settings.weather_venue_limit (None = unlimited)
"""

import json
import logging
import shutil
import time
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.canonical.venues import resolve_venue
from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.logging_redact import safe_error_text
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
from gbsv_nfl.pipeline.forecast_weather import (
    FILL_REFRESH_AFTER,
    load_snapshot,
    pick_forecast,
    write_snapshot,
)
from gbsv_nfl.pipeline.model_artifacts import (
    _open_blob_container,
    compute_training_data_hash,
    load_latest_prediction_artifact,
    load_stale_prediction_artifact,
    model_code_fingerprint,
    save_prediction_artifact,
)
from gbsv_nfl.pipeline.training_schedule import (
    decoupled_training_enabled,
    final_game_ids,
    training_input_signature,
)
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.virtual_crossing import VirtualCrossing, normalize_weather_response
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observation_store import ObservationStoreProtocol, create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.storage.train_checkpoint import TrainBudget, TrainCheckpoint, TrainDeferred
from gbsv_nfl.storage.weather import WeatherStore

logger = logging.getLogger(__name__)


def build_target_quality_entry(
    target_column: str,
    target_preds: list[dict[str, Any]],
    fold_skips: list[Any],
    now_utc: datetime,
    training_data_hash: str,
) -> dict[str, Any]:
    """Build quality_by_target entry for one target during training.
    
    REGRESSION FIX: This function ensures artifact_provenance is included
    in training output. Bug was training overwrote quality_refresh JSON
    without provenance (16:29:28 CST training overwrote 16:25:36 CST refresh).
    
    Args:
        target_column: Target name (e.g. "spread", "home_win")
        target_preds: Trained predictions for this target
        fold_skips: List of fold skip records
        now_utc: Training timestamp
        training_data_hash: Hash of training dataset
        
    Returns:
        Dictionary with model_kind, quality_blockers, artifact_provenance, etc.
    """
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
    
    return {
        "model_kind": model_kind,
        "model_variant": PRODUCTION_VARIANTS.get(target_column),
        "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
        "model_quality": model_quality,
        "quality_blockers": list(quality_blockers),
        "artifact_provenance": {
            "trained_at_utc": now_utc.isoformat(),
            "training_data_hash": training_data_hash[:16],
            "model_code_fingerprint": model_code_fingerprint()[:16],
            "deployment_compatible": True,
            "compatibility_issues": [],
            "source": "walk_forward_training",
        },
        "metrics": quality_metrics,
        "prediction_count": len(target_preds),
        "fold_skip_count": len(fold_skips),
    }


def train_checkpoint_key(season: int, train_min_season: int, use_historical_store: bool) -> str:
    """Train-checkpoint slot key: model code fingerprint, input policy, train window."""
    return (
        f"{model_code_fingerprint()}|{MODEL_INPUT_POLICY_VERSION}|"
        f"min={train_min_season}|season={season}|hist={use_historical_store}"
    )


def _open_train_checkpoint(
    season: int,
    train_min_season: int,
    use_historical_store: bool,
    now_utc: datetime,
    final_ids: frozenset[str] | None = None,
) -> TrainCheckpoint | None:
    """Blob checkpoint for this season's train, or None when blob storage is absent."""
    container = _open_blob_container()
    if container is None:
        return None
    key = train_checkpoint_key(season, train_min_season, use_historical_store)
    try:
        return TrainCheckpoint(container, season, key, now_utc, final_game_ids=final_ids)
    except Exception:
        logger.warning("train checkpoint unavailable; training without resume", exc_info=True)
        return None

ODDS_FRESHNESS_HOURS = 4
# Post-game ledger enrichment can take many minutes; run it only with this much budget left.
POST_GAME_MIN_REMAINING_SECONDS = 600.0


def check_odds_freshness(
    obs_store: ObservationStoreProtocol,
    now_utc: datetime,
    freshness_hours: int = ODDS_FRESHNESS_HOURS,
) -> bool:
    """Check if stored odds are fresh enough."""
    cutoff = now_utc - timedelta(hours=freshness_hours)
    counter = getattr(obs_store, "count_between_utc", None)
    if callable(counter):
        # Count only (SQL: index range); never materialise the window's observations.
        count = int(counter(cutoff, now_utc))
    else:
        count = len(obs_store.between_utc(cutoff, now_utc))

    if not count:
        logger.warning("No odds observations found in last %d hours", freshness_hours)
        return False

    logger.info("Found %d recent odds observations (last %d hours)", count, freshness_hours)
    return True



# Visual Crossing only forecasts ~15 days out (beyond that it returns climate
# normals), and the daily quota is ~1000 records. Fetching every remaining game of
# the season (~200 x 6 hourly records per run) exhausted the quota on 2026-10-19,
# so 18/32 near-term games got no forecast. Only near-term games are fetched, the
# soonest kickoff first, so the quota is spent where the forecast matters.
WEATHER_FORECAST_HORIZON = timedelta(days=8)


# One freshness age for the pipeline weather stage and the hourly fill refresh.
WEATHER_FRESH_AGE = FILL_REFRESH_AFTER


def weather_fetch_candidates(
    records: Any,
    now_utc: datetime,
    horizon: timedelta = WEATHER_FORECAST_HORIZON,
    *,
    fresh_game_ids: frozenset[str] | set[str] = frozenset(),
) -> list[Any]:
    """Spend quota on missing forecasts first, then kickoff time.

    The old nearest-game-only order exhausted the per-refresh budget on
    repeatedly fetched games and starved future matchups. The empty default
    preserves historical ordering for callers without a coverage snapshot.
    """
    return sorted(
        (
            record
            for record in records
            if record.game.status == GameStatus.SCHEDULED
            and now_utc < record.game.scheduled_start_utc <= now_utc + horizon
        ),
        key=lambda record: (
            record.game.game_id in fresh_game_ids,
            record.game.scheduled_start_utc,
        ),
    )


def run_model_pipeline(
    settings: Settings,
    season: int,
    now_utc: datetime,
    window_type: str,
    train_models: bool = False,
    train_min_season: int | None = None,
    use_historical_store: bool = False,
    live_board_clock: bool = False,
) -> dict[str, Any]:
    """Execute model pipeline: features + predictions + board publish.
    
    OPERATIONAL MODES:
    - Daily window (train_models=True): Full train + save artifact
    - Kickoff window (train_models=False): Load artifact, filter to current games
    
    Args:
        settings: Application settings
        season: NFL season
        now_utc: Current UTC time
        window_type: "daily" or "kickoff"
        train_models: If True, train models; if False, load from artifact
        train_min_season: Earliest season for training
        use_historical_store: If True, read pre-kickoff lines from historical store
        
    Returns:
        Result dictionary with pipeline run summary
        
    Raises:
        RuntimeError: If predict-only mode requested but no valid artifact exists
    """
    effective_train_min_season = (
        DEFAULT_TRAIN_MIN_SEASON if train_min_season is None else train_min_season
    )
    # Flex drains a long timer execution and kills it ~60 min later; train work is
    # bounded per invocation and resumed from the blob checkpoint (TrainDeferred).
    budget = TrainBudget.from_environment() if train_models else None
    
    # Read weather limit from settings (None = unlimited)
    weather_limit = settings.weather_venue_limit
    
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    weather_store = WeatherStore(settings.gbsv_nfl_data_dir)

    ingestion_errors: list[dict[str, str]] = []
    ingestion_skips: list[dict[str, str]] = []
    weather_rows_persisted = 0
    # Coverage loaded for freshness; carried into this run's snapshot so a
    # partial worker store cannot erase other workers' forecasts.
    existing_forecasts: list[Any] = []

    # 0) Hydrate live odds store from blob (ephemeral /tmp on Flex Consumption)
    from gbsv_nfl.storage.blob_sync import hydrate_live_observation_store

    # SQL backend reads quotes from Azure SQL; skip the ~550 MB SQLite download,
    # which competes for the 2 GB instance memory during training.
    needs_sqlite = settings.store_backend.lower() != "sql"
    hydrated_odds = needs_sqlite and hydrate_live_observation_store(settings.gbsv_nfl_data_dir)
    if needs_sqlite and not hydrated_odds:
        logger.warning(
            "Live observation store was not hydrated from blob; "
            "freshness check and market lines use local disk only"
        )
    obs_store = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings)

    # 1) Schedule (required)
    schedule = NflverseSchedules(raw_store).fetch(season)

    # 2) Odds freshness check (read stored, don't capture)
    odds_fresh = check_odds_freshness(obs_store, now_utc, ODDS_FRESHNESS_HOURS)
    board_status = "ready"
    
    if not odds_fresh:
        if train_models:
            # Daily training: warn but proceed (has historical data)
            logger.warning(
                "Odds observations stale (>%d hours). "
                "Daily training proceeding with historical data.",
                ODDS_FRESHNESS_HOURS,
            )
            ingestion_errors.append({
                "stage": "odds_freshness_check",
                "error_type": "StaleOddsWarning",
                "error": f"No odds observations in last {ODDS_FRESHNESS_HOURS} hours",
            })
        else:
            # Kickoff prediction: mark board degraded/blocked
            logger.error(
                "Odds observations stale (>%d hours). Kickoff window predictions DEGRADED.",
                ODDS_FRESHNESS_HOURS,
            )
            board_status = "degraded"
            ingestion_errors.append({
                "stage": "odds_freshness_check",
                "error_type": "StaleOddsBlocking",
                "error": (
                    f"No odds observations in last {ODDS_FRESHNESS_HOURS} hours - "
                    f"board degraded"
                ),
            })
    
    # 3) Weather (budget-limited from settings)
    if settings.virtual_crossing_api_key and settings.virtual_crossing_api_key.get_secret_value():
        adapter_vc = VirtualCrossing(
            settings.virtual_crossing_api_key.get_secret_value(),
            raw_store,
        )
        weather_count = 0
        try:
            existing_forecasts = load_snapshot(
                settings.gbsv_nfl_data_dir, now_utc, _open_blob_container()
            )
        except Exception as error:
            logger.warning("Weather coverage snapshot unavailable: %s", type(error).__name__)
            existing_forecasts = []
        fresh_game_ids: set[str] = set()
        for candidate in weather_fetch_candidates(schedule.records, now_utc):
            try:
                candidate_venue = resolve_venue(candidate.venue_observation.source_venue_id)
                cached_forecast = pick_forecast(
                    existing_forecasts,
                    candidate_venue.venue_id,
                    candidate.game.scheduled_start_utc,
                    now_utc,
                )
                if (
                    cached_forecast is not None
                    and cached_forecast.temp is not None
                    and cached_forecast.wind is not None
                    and timedelta(0)
                    <= now_utc - cached_forecast.ingested_at_utc
                    <= WEATHER_FRESH_AGE
                ):
                    fresh_game_ids.add(candidate.game.game_id)
            except (AttributeError, TypeError, ValueError) as error:
                logger.warning(
                    "Weather freshness unresolved for %s: %s",
                    candidate.game.game_id, type(error).__name__
                )
        horizon_records = weather_fetch_candidates(
            schedule.records, now_utc, fresh_game_ids=fresh_game_ids
        )
        logger.info(
            "WEATHER_FETCH_PRIORITY: candidates=%d fresh=%d missing=%d limit=%s",
            len(horizon_records),
            len(fresh_game_ids),
            len(horizon_records) - len(fresh_game_ids),
            weather_limit,
        )
        for record in horizon_records:
            if record.game.game_id in fresh_game_ids:
                continue
            if weather_limit is not None and weather_count >= weather_limit:
                ingestion_skips.append({
                    "stage": "virtual_crossing",
                    "reason": f"weather venue limit {weather_limit} reached",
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
                if "429" in str(error):
                    # Quota exhausted: every further venue burns ~1.7 min of
                    # retries (seen: 30+ min per run). Stop for this run.
                    ingestion_skips.append({
                        "stage": "virtual_crossing",
                        "reason": "rate limited (429); remaining weather fetches skipped",
                    })
                    logger.warning("Visual Crossing rate limited; skipping remaining venues")
                    break
    else:
        ingestion_skips.append({
            "stage": "virtual_crossing",
            "reason": "VIRTUAL_CROSSING_API_KEY not configured",
        })
    
    # 4) Train or load predictions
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
    dataset_row_count = 0
    feature_frame: Any = None
    cached_features_path: Path | None = None
    source_gaps: list[dict[str, str]] = []
    training_data_hash = ""
    
    checkpoint: TrainCheckpoint | None = None
    stale_reason: str | None = None
    if train_models:
        # TRAINING MODE: Build dataset, train all models, save artifact
        logger.info("Training mode: building dataset and training %d targets", len(target_columns))
        stage_started = time.monotonic()
        checkpoint = (
            _open_train_checkpoint(
                season,
                effective_train_min_season,
                use_historical_store,
                now_utc,
                final_game_ids(schedule.records),
            )
            if budget is not None and budget.enabled
            else None
        )
        if checkpoint is not None and checkpoint.attempt > 1 and checkpoint.resumed:
            logger.info(
                "Resuming train from checkpoint: attempt=%d rows=%d",
                checkpoint.attempt,
                checkpoint.row_count,
            )

        df = build_dataset(
            settings.gbsv_nfl_data_dir,
            season,
            min_season=effective_train_min_season,
            use_historical_store=use_historical_store,
            checkpoint=checkpoint,
            budget=budget,
        )
        
        if df.empty:
            raise RuntimeError("Dataset is empty; refusing to write empty pipeline artifacts")
        
        dataset_row_count = len(df)
        feature_frame = df
        source_gaps = list(df.attrs.get("source_gaps", []))
        training_data_hash = compute_training_data_hash(df)
        
        logger.info(
            "Training dataset ready: rows=%d elapsed_s=%.1f",
            len(df),
            time.monotonic() - stage_started,
        )
        for target_column in target_columns:
            fold_skips: list[FoldSkip] = []
            target_started = time.monotonic()
            saved = (
                checkpoint.get_target(target_column, training_data_hash)
                if checkpoint is not None
                else None
            )
            if saved is not None:
                target_preds, saved_skips = saved
                fold_skips = [FoldSkip(**skip) for skip in saved_skips]
                logger.info(
                    "Target %s restored from train checkpoint: rows=%d",
                    target_column,
                    len(target_preds),
                )
            else:
                if checkpoint is not None and budget is not None and budget.expired():
                    raise TrainDeferred(
                        f"target:{target_column}",
                        checkpoint.attempt,
                        f"elapsed_s={budget.elapsed_s():.0f}",
                    )
                target_preds = predict_target_with_variant(
                    df, target_column, fold_skips=fold_skips
                )
                if checkpoint is not None:
                    checkpoint.put_target(
                        target_column,
                        training_data_hash,
                        target_preds,
                        [asdict(skip) for skip in fold_skips],
                    )
                logger.info(
                    "Trained target %s: rows=%d elapsed_s=%.1f",
                    target_column,
                    len(target_preds),
                    time.monotonic() - target_started,
                )
            
            fold_skips_by_target[target_column] = [asdict(skip) for skip in fold_skips]
            quality_entry = build_target_quality_entry(
                target_column,
                target_preds,
                fold_skips,
                now_utc,
                training_data_hash,
            )
            quality_by_target[target_column] = quality_entry
            
            for p in target_preds:
                p["model_quality"] = quality_entry["model_quality"]
                p["model_quality_blockers"] = quality_entry["quality_blockers"]
                p["model_variant"] = PRODUCTION_VARIANTS.get(target_column)
            
            preds.extend(target_preds)
        
        logger.info(
            "Training complete: %d predictions (attempt=%d, budget_elapsed_s=%.0f)",
            len(preds),
            checkpoint.attempt if checkpoint is not None else 1,
            budget.elapsed_s() if budget is not None else -1.0,
        )
        
    else:
        # PREDICT-ONLY MODE: Load artifact from last training run
        logger.info("Predict-only mode: loading artifact from last training run")
        
        # Local /tmp first, then the blob model cache. Stale artifacts (age, model
        # code fingerprint, policy, train window) return None and we retrain.
        result = load_latest_prediction_artifact(
            settings.gbsv_nfl_data_dir,
            season,
            now_utc=now_utc,
            model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
            train_min_season=effective_train_min_season,
        )
        
        if result is None and decoupled_training_enabled():
            # Decoupled: keep scoring on the last-good artifact; model_train_timer
            # retrains (queued by the scoring timer). Never a 35-45 min inline train.
            stale = load_stale_prediction_artifact(
                settings.gbsv_nfl_data_dir,
                season,
                now_utc=now_utc,
                model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
                train_min_season=effective_train_min_season,
            )
            if stale is not None:
                stale_artifact, stale_predictions, stale_reason = stale
                result = (stale_artifact, stale_predictions)

        if result is None:
            # BOOTSTRAP: No artifact, train models now (first run or model version change)
            logger.warning(
                "No prediction artifact found for season %d. "
                "Bootstrapping with full training run (first run or version upgrade)",
                season,
            )
            return run_model_pipeline(
                settings=settings,
                season=season,
                now_utc=now_utc,
                window_type=f"{window_type}-bootstrap",
                train_models=True,
                train_min_season=train_min_season,
            )
        
        artifact, artifact_predictions = result
        
        if artifact.features_path:
            cached_features_path = settings.gbsv_nfl_data_dir / artifact.features_path

        # Use predictions from artifact
        preds = artifact_predictions
        dataset_row_count = artifact.dataset_row_count
        training_data_hash = artifact.training_data_hash
        
        # Build quality summary from artifact metadata
        # CRITICAL: Artifact compatibility (code/policy fingerprints) does NOT prove
        # held-out validation. Preserve source quality_blockers; never clear them.
        quality_by_target = {}
        for target in target_columns:
            target_preds_count = sum(1 for p in preds if p.get("target") == target)
            target_preds = [p for p in preds if p.get("target") == target]
            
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
            if stale_reason:
                quality_by_target[target]["artifact_stale_reason"] = stale_reason
        
        logger.info(
            "Loaded predictions from artifact: trained_at=%s, predictions=%d, hash=%s",
            artifact.trained_at_utc.isoformat(),
            len(preds),
            training_data_hash[:16],
        )
    
    # A hosted run may ingest weather after its scheduling timestamp. Stamp
    # the serving board with the time its inputs actually became available.
    # Offline / historical runs retain the explicit frozen as-of timestamp.
    board_as_of_utc = datetime.now(UTC) if live_board_clock else now_utc

    # 5) Write pipeline artifacts
    today_str = now_utc.strftime("%Y-%m-%d")
    out_dir = settings.gbsv_nfl_data_dir / "pipeline" / today_str
    out_dir.mkdir(parents=True, exist_ok=True)
    # Publish new forecast observations locally BEFORE rebuilding this run's board.
    # The hosted wrapper uploads this snapshot only after computation completes.
    try:
        snapshot_path = write_snapshot(
            settings.gbsv_nfl_data_dir, out_dir, board_as_of_utc, existing_forecasts
        )
        if snapshot_path is None:
            logger.warning("WEATHER_SNAPSHOT_MISSING: no local forecast observations")
    except (OSError, ValueError, TypeError) as error:
        logger.warning("WEATHER_SNAPSHOT_FAILED: %s", type(error).__name__)

    with open(out_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2, allow_nan=False)

    # Picks/readiness require features.json beside predictions.json (dropped by
    # d7d3b9a, leaving every run "artifact missing"). Training runs write the
    # fresh frame; predict-only runs carry forward the latest trained frame.
    features_path = out_dir / "features.json"
    if train_models and feature_frame is not None:
        feature_frame.to_json(features_path, orient="records", indent=2)
    else:
        prior = sorted(
            p
            for p in (settings.gbsv_nfl_data_dir / "pipeline").glob("*/features.json")
            if p.parent != out_dir
        )
        if prior:
            shutil.copyfile(prior[-1], features_path)
        elif cached_features_path is not None and cached_features_path.exists():
            # Fresh instance: the daily run's frame comes from the blob model cache.
            shutil.copyfile(cached_features_path, features_path)
        else:
            logger.warning("No features.json available to carry forward into %s", out_dir)
    
    if train_models:
        # After features.json so kickoff windows on a fresh instance get both.
        save_prediction_artifact(
            data_dir=settings.gbsv_nfl_data_dir,
            season=season,
            train_min_season=effective_train_min_season,
            dataset_row_count=dataset_row_count,
            training_data_hash=training_data_hash,
            model_input_policy_version=MODEL_INPUT_POLICY_VERSION,
            predictions=preds,
            target_count=len(target_columns),
            now_utc=now_utc,
            features_path=features_path if feature_frame is not None else None,
        )
        logger.info("Prediction artifact saved (local + blob model cache)")
        if checkpoint is not None:
            checkpoint.mark_completed(
                now_utc.strftime("%Y%m%dT%H%M%SZ"),
                input_signature=training_input_signature(checkpoint.key, schedule.records),
            )

    fg_quality = quality_by_target.get("home_win", {})
    model_quality_summary = str(fg_quality.get("model_quality", "unknown"))
    fg_blockers = fg_quality.get("quality_blockers", [])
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
                "board_status": board_status,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    
    run_record_text = json.dumps(
            {
                "season": season,
                "window_type": window_type,
                "train_models": train_models,
                "board_status": board_status,
                "run_started_utc": now_utc.isoformat(),
                "run_completed_utc": datetime.now(UTC).isoformat(),
                "ingestion_errors": ingestion_errors,
                "ingestion_skips": ingestion_skips,
                "weather_venue_limit": weather_limit,
                "weather_rows_persisted": weather_rows_persisted,
                "source_gaps": source_gaps,
                "fold_skips_by_target": fold_skips_by_target,
                "train_min_season": effective_train_min_season,
                "dataset_row_count": dataset_row_count,
                "training_data_hash": training_data_hash[:16] if training_data_hash else "",
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "production_variants": PRODUCTION_VARIANTS,
            },
            indent=2,
            allow_nan=False,
        )
    (out_dir / "pipeline_run.json").write_text(run_record_text, encoding="utf-8")
    if train_models:
        # Survives later same-day kickoff/predict runs that overwrite pipeline_run.json.
        (out_dir / "pipeline_run_daily.json").write_text(run_record_text, encoding="utf-8")
    
    # Post-game enrichment (daily runs only)
    post_game_enrichment: dict[str, Any] = {}
    if (
        train_models
        and budget is not None
        and budget.remaining_s() < POST_GAME_MIN_REMAINING_SECONDS
    ):
        # The model cache is already published; leave the drain window for the board
        # and artifact upload. Enrichment looks back 7 days, so the next run catches up.
        logger.warning(
            "POST_GAME_ENRICHMENT_SKIPPED: train budget nearly spent (elapsed_s=%.0f)",
            budget.elapsed_s(),
        )
        post_game_enrichment = {"skipped": "train budget nearly spent"}
    elif train_models:
        from gbsv_nfl.pipeline.post_game import enrich_completed_games
        try:
            # 1H/1Q grading needs the season's pbp file (~100 MB parsed, ~0.5 GB peak
            # RSS); it runs in post_game_enrichment_timer, not after training here.
            post_game_enrichment = enrich_completed_games(
                settings.gbsv_nfl_data_dir,
                season=season,
                lookback_days=7,
                grade_periods=False,
            )
            logger.info("Post-game enrichment: %s", post_game_enrichment)
        except Exception as error:
            logger.warning("Post-game enrichment failed: %s", error)
            post_game_enrichment = {"error": safe_error_text(error)}
    
    # 6) Rebuild serving board from hydrated odds (no paid capture here)
    board_refresh: dict[str, Any] = {}
    try:
        from gbsv_nfl.pipeline.board import run_prediction_board

        board_result = run_prediction_board(
            settings,
            season,
            capture_limit=0,
            now_utc=board_as_of_utc,
            unlock_staking=False,
        )
        board_refresh = {
            "run_id": board_result.run_id,
            "game_count": board_result.game_count,
            "quoted_cell_games": board_result.quoted_cell_games,
            "board_sha256": board_result.board_sha256,
            "output_dir": board_result.output_dir,
        }
        logger.info(
            "Board refreshed after pipeline: run_id=%s games=%d quoted_games=%d",
            board_result.run_id,
            board_result.game_count,
            board_result.quoted_cell_games,
        )
    except Exception as error:
        logger.exception("Board refresh after pipeline failed: %s", error)
        board_refresh = {"error": f"{type(error).__name__}: {safe_error_text(error, limit=300)}"}
        ingestion_errors.append(
            {
                "stage": "board_refresh",
                "error_type": type(error).__name__,
                "error": safe_error_text(error, limit=300),
            }
        )

    logger.info(
        "Model pipeline complete: season=%d, window=%s, train=%s, predictions=%d, status=%s",
        season,
        window_type,
        train_models,
        len(preds),
        board_status,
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
        "board_status": board_status,
        "board_refresh": board_refresh,
        "stale_artifact_reason": stale_reason,
    }
