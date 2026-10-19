"""Timer-triggered pipeline orchestration with distributed locks and idempotency."""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.concurrency.idempotency import (
    IdempotencyRecord,
    IdempotencyTracker,
    model_pipeline_key,
    odds_capture_key,
)
from gbsv_nfl.concurrency.locks import (
    DistributedLock,
    LockAcquisitionError,
    lock_blob_name,
)
from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshots
from gbsv_nfl.pipeline.board import run_prediction_board
from gbsv_nfl.pipeline.forecast_weather import write_snapshot
from gbsv_nfl.pipeline.kickoff_windows import (
    KICKOFF_LEAD_TIME_MINUTES,
    PREGAME_BOARD_LEAD_TIME_MINUTES,
    detect_upcoming_kickoff_windows,
    get_current_nfl_season,
    get_daily_pipeline_window,
    is_daily_pipeline_window,
)
from gbsv_nfl.pipeline.model_artifacts import model_code_fingerprint
from gbsv_nfl.pipeline.model_pipeline import run_model_pipeline
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import (
    hydrate_live_observation_store,
    persist_data_dir,
    publish_artifacts,
)
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.storage.train_checkpoint import MAX_TRAIN_ATTEMPTS, TrainDeferred

logger = logging.getLogger(__name__)


def _upload_pipeline_artifacts_after_execution(
    settings: Settings,
    result: dict[str, Any],
    window_type: str,
    window_key: str,
) -> dict[str, Any]:
    """Upload pipeline artifacts to blob storage after successful execution.

    Args:
        settings: Application settings
        result: Result dictionary from run_model_pipeline_with_idempotency
        window_type: Type of window (daily/kickoff)
        window_key: Window identifier

    Returns:
        Upload status dict with 'status' ('success'/'failed'/'skipped'),
        optional 'uploaded_count' or 'error'
    """
    try:
        # Get pipeline directory from result
        result_summary = result.get("result", {})
        pipeline_dir_str = result_summary.get("pipeline_dir")

        if not pipeline_dir_str:
            logger.error(
                "UPLOAD_FAILED: pipeline_dir missing from result, window=%s, type=%s",
                window_key,
                window_type,
            )
            return {"status": "skipped", "reason": "pipeline_dir missing from result"}

        pipeline_dir = Path(pipeline_dir_str)

        if not pipeline_dir.exists():
            logger.error(
                "UPLOAD_FAILED: pipeline_dir does not exist: %s, window=%s, type=%s",
                pipeline_dir,
                window_key,
                window_type,
            )
            return {
                "status": "skipped",
                "reason": f"pipeline_dir does not exist: {pipeline_dir}",
            }

        # Forecast weather snapshot for the board's stats model (best effort).
        try:
            write_snapshot(settings.gbsv_nfl_data_dir, pipeline_dir, datetime.now(UTC))
        except Exception as error:
            logger.warning("weather forecast snapshot failed: %s", error)

        # Upload artifacts using publish_artifacts (uploads latest pipeline folder only)
        uploaded_count = publish_artifacts(
            settings.gbsv_nfl_data_dir,
            only_latest_pipeline=True,
        )

        logger.info(
            "PIPELINE_ARTIFACTS_UPLOADED: window=%s, type=%s, uploaded_count=%d",
            window_key,
            window_type,
            uploaded_count,
        )

        return {"status": "success", "uploaded_count": uploaded_count}

    except Exception as error:
        # Log loudly but don't raise - upload failure shouldn't kill the pipeline
        logger.error(
            "UPLOAD_FAILED: Failed to upload pipeline artifacts: window=%s, type=%s, error=%s",
            window_key,
            window_type,
            error,
            exc_info=True,
            extra={
                "custom_dimensions": {
                    "alert": "pipeline_upload_failure",
                    "severity": "high",
                    "window_key": window_key,
                    "window_type": window_type,
                }
            },
        )
        return {"status": "failed", "error": str(error)[:200]}


def run_odds_capture_with_idempotency(
    settings: Settings,
    season: int,
    now: datetime,
    container: Any,  # ContainerClient
    force: bool,
) -> dict[str, Any]:
    """Execute odds capture with idempotency tracking.

    Args:
        settings: Application settings
        season: NFL season
        now: Current UTC time
        container: Azure Container client for idempotency storage
        force: Bypass idempotency check (explicit override, logged)

    Returns:
        Result dictionary with status and captured data summary
    """
    # Idempotency check: avoid duplicate captures in same window
    capture_start = now.replace(minute=0, second=0, microsecond=0)
    capture_end = capture_start.replace(hour=23, minute=59, second=59)
    max_events = settings.hosted_capture_limit

    idempotency_key = odds_capture_key(
        season=season,
        capture_start_utc=capture_start,
        capture_end_utc=capture_end,
        region=settings.the_odds_api_regions,
        max_events=max_events,
    )

    tracker = IdempotencyTracker(container, data_dir=settings.gbsv_nfl_data_dir)
    existing = tracker.check_existing(idempotency_key, force=force)

    if existing is not None:
        logger.info(
            "Idempotent odds capture: reusing run_id=%s, captured_at=%s",
            existing.run_id,
            existing.completed_utc.isoformat(),
        )
        return {
            "status": "idempotent",
            "reused_run_id": existing.run_id,
            "original_capture_utc": existing.completed_utc.isoformat(),
            "result": existing.result_summary,
        }

    # Execute fresh capture
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    logger.info(
        "Starting odds capture: run_id=%s, season=%d, max_events=%d, force=%s",
        run_id,
        season,
        max_events,
        force,
    )

    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    obs_store = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings)
    schedule = NflverseSchedules(raw_store).fetch(season)

    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        raise ValueError("The Odds API key not configured")

    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)

    try:
        result = capture_next_odds_snapshots(
            adapter,
            schedule.records,
            obs_store,
            region=settings.the_odds_api_regions,
            max_events=max_events,
            now_utc=now,
        )

        result_summary = {
            "captured_event_count": result.candidate_event_count,
            "game_ids": result.game_ids,
            "observation_count": result.observed_count,
        }

        # Record successful idempotent completion
        record = IdempotencyRecord(
            key=idempotency_key,
            run_id=run_id,
            started_utc=now,
            completed_utc=datetime.now(UTC),
            success=True,
            result_summary=result_summary,
        )
        tracker.record_completion(record)

        logger.info(
            "Odds capture complete: run_id=%s, events=%d, observations=%d",
            run_id,
            result.candidate_event_count,
            result.observed_count,
        )

        return {"status": "captured", "run_id": run_id, "result": result_summary}

    except Exception as error:
        logger.exception("Odds capture failed: run_id=%s, error=%s", run_id, error)

        # Record failed attempt
        record = IdempotencyRecord(
            key=idempotency_key,
            run_id=run_id,
            started_utc=now,
            completed_utc=datetime.now(UTC),
            success=False,
            result_summary={},
            error=f"{type(error).__name__}: {str(error)[:500]}",
        )
        tracker.record_completion(record)

        raise


def run_model_pipeline_with_idempotency(
    settings: Settings,
    season: int,
    now: datetime,
    container: Any,  # ContainerClient
    window_key: str,
    force: bool,
) -> dict[str, Any]:
    """Execute model pipeline with idempotency tracking.

    Args:
        settings: Application settings
        season: NFL season
        now: Current UTC time
        container: Azure Container client for idempotency storage
        window_key: Unique window identifier (kickoff or daily)
        force: Bypass idempotency check (explicit override, logged)

    Returns:
        Result dictionary with status and pipeline summary
    """
    # Idempotency check: avoid duplicate pipeline runs for same window
    idempotency_key = model_pipeline_key(
        season=season,
        run_date=now,
        window_key=window_key,
        train_min_season=2018,  # Default constant
        weather_limit=3,
    )

    tracker = IdempotencyTracker(container, data_dir=settings.gbsv_nfl_data_dir)
    existing = tracker.check_existing(idempotency_key, force=force)

    if existing is not None:
        logger.info(
            "Idempotent model pipeline: reusing run_id=%s, completed_at=%s, window=%s",
            existing.run_id,
            existing.completed_utc.isoformat(),
            window_key,
        )
        return {
            "status": "idempotent",
            "reused_run_id": existing.run_id,
            "original_completion_utc": existing.completed_utc.isoformat(),
            "window_key": window_key,
            "result": existing.result_summary,
        }

    # Execute fresh pipeline run
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    logger.info(
        "Starting model pipeline: run_id=%s, season=%d, window=%s, force=%s",
        run_id,
        season,
        window_key,
        force,
    )

    # Determine if this is a training window (daily) or predict-only (kickoff)
    train_models = window_key.startswith("daily:")

    try:
        result = run_model_pipeline(
            settings=settings,
            season=season,
            now_utc=now,
            window_type="daily" if train_models else "kickoff",
            train_models=train_models,
            train_min_season=None,
        )

        result_summary = {
            "pipeline_dir": result["pipeline_dir"],
            "dataset_row_count": result["dataset_row_count"],
            "prediction_count": result["prediction_count"],
            "model_quality": result["model_quality"],
        }

        # Record successful idempotent completion
        record = IdempotencyRecord(
            key=idempotency_key,
            run_id=run_id,
            started_utc=now,
            completed_utc=datetime.now(UTC),
            success=True,
            result_summary=result_summary,
        )
        tracker.record_completion(record)

        logger.info(
            "Model pipeline complete: run_id=%s, window=%s, predictions=%d, quality=%s",
            run_id,
            window_key,
            result["prediction_count"],
            result["model_quality"],
        )

        return {
            "status": "executed",
            "run_id": run_id,
            "window_key": window_key,
            "result": result_summary,
        }

    except TrainDeferred as deferred:
        # Budget spent before Flex's drain kill: progress is in the blob checkpoint and
        # no idempotency record is written, so the next attempt resumes this window.
        logger.warning(
            "PIPELINE_TRAIN_DEFERRED: run_id=%s, window=%s, stage=%s, attempt=%d, %s",
            run_id,
            window_key,
            deferred.stage,
            deferred.attempt,
            deferred.detail,
        )
        return {
            "status": "deferred",
            "run_id": run_id,
            "window_key": window_key,
            "attempt": deferred.attempt,
            "result": {"deferred_stage": deferred.stage, "detail": deferred.detail},
        }

    except Exception as error:
        logger.exception(
            "Model pipeline failed: run_id=%s, window=%s, error=%s", run_id, window_key, error
        )

        # Record failed attempt
        record = IdempotencyRecord(
            key=idempotency_key,
            run_id=run_id,
            started_utc=now,
            completed_utc=datetime.now(UTC),
            success=False,
            result_summary={},
            error=f"{type(error).__name__}: {str(error)[:500]}",
        )
        tracker.record_completion(record)

        raise


def _hydrate_live_odds_if_needed(settings: Settings) -> bool:
    """Pull the ~550 MB SQLite odds store only when a SQLite backend reads it.

    With STORE_BACKEND=sql quotes come from Azure SQL; downloading the file every
    15 minutes starved the Flex instance (storage client failures, host unhealthy).
    """
    if settings.store_backend.lower() == "sql":
        logger.info("Skipping SQLite odds hydrate: store_backend=sql")
        return False
    return hydrate_live_observation_store(settings.gbsv_nfl_data_dir)


# Rebuild the board off-window once latest.json is older than this (API max is 8h).
STALE_BOARD_MAX_AGE_SECONDS = 6 * 3600
LATEST_BOARD_BLOB = "predictions/latest.json"


def _latest_board_age_seconds(container: Any, now: datetime) -> float | None:
    """Age of predictions/latest.json in blob storage, or None when unknown."""
    if container is None:
        return None
    try:
        props = container.get_blob_client(LATEST_BOARD_BLOB).get_blob_properties()
        modified = props.last_modified
    except Exception as error:
        logger.warning("Could not read latest board age: %s", error)
        return None
    if modified is None:
        return None
    if modified.tzinfo is None:
        modified = modified.replace(tzinfo=UTC)
    age: float = (now - modified).total_seconds()
    return age


def _refresh_prediction_board_lean(
    settings: Settings,
    season: int,
    *,
    reason: str,
) -> dict[str, Any]:
    """Hydrate odds and rebuild predictions/latest.json without a full model pipeline.

    Flex HTTP and cold /tmp make full hydrate_data_dir / model runs unreliable for
    board freshness. Kickoff timers call this so the board updates before games even
    when the heavier predict path stalls.
    """
    hydrated = _hydrate_live_odds_if_needed(settings)
    board_result = run_prediction_board(
        settings,
        season,
        capture_limit=0,
        unlock_staking=settings.gbsv_nfl_unlock_staking,
    )
    persisted = persist_data_dir(settings.gbsv_nfl_data_dir)
    logger.info(
        "BOARD_REFRESH_LEAN: reason=%s, season=%d, hydrated_odds=%s, run_id=%s, "
        "games=%d, persisted=%d",
        reason,
        season,
        hydrated,
        board_result.run_id,
        board_result.game_count,
        persisted,
    )
    return {
        "status": "executed",
        "reason": reason,
        "hydrated_odds": hydrated,
        "run_id": board_result.run_id,
        "game_count": board_result.game_count,
        "board_sha256": board_result.board_sha256,
        "persisted_blob_count": persisted,
        "staking_policy": "PASS",
    }


MANUAL_REQUEST_DAILY_GUARD_MINUTES = 120


def _schedule_train_resume(
    container: Any, season: int, now: datetime, result: dict[str, Any]
) -> dict[str, Any] | None:
    """Queue one resume request after a deferred window train (bounded attempts)."""
    from gbsv_nfl.pipeline.run_requests import enqueue_request, has_queued_request

    if container is None or result.get("status") != "deferred":
        return None
    attempt = int(result.get("attempt") or 1)
    if attempt >= MAX_TRAIN_ATTEMPTS:
        logger.error(
            "PIPELINE_TRAIN_ABANDONED: attempt=%d reached max %d; not requeued",
            attempt,
            MAX_TRAIN_ATTEMPTS,
        )
        return None
    try:
        if has_queued_request(container, mode="train", season=season):
            return None
        return enqueue_request(
            container, mode="train", season=season, force=False, now=now, resume=True
        )
    except Exception as error:
        logger.warning("Could not queue train resume: %s", error)
        return None


def _superseded_by_newer_artifact(container: Any, season: int, requested_utc: str) -> bool:
    """True when the model cache already holds a current-code train newer than the request."""
    from gbsv_nfl.pipeline.model_artifacts import latest_blob_manifest

    manifest = latest_blob_manifest(container, season)
    if manifest is None:
        return False
    try:
        trained = datetime.fromisoformat(str(manifest["trained_at_utc"]))
        requested = datetime.fromisoformat(requested_utc)
    except (KeyError, ValueError):
        return False
    return trained >= requested and manifest.get("model_code_fingerprint") == (
        model_code_fingerprint()
    )


def _run_queued_manual_request(
    settings: Settings, now: datetime, container: Any
) -> dict[str, Any] | None:
    """Claim and execute the oldest queued manual request (one per tick)."""
    from gbsv_nfl.pipeline.run_requests import claim_next_request, write_status

    # A full run takes ~70 min and the timer is a singleton: starting one shortly
    # before the daily window would make the scheduled daily run miss its window.
    if any(
        is_daily_pipeline_window(now + timedelta(minutes=m))
        for m in range(0, MANUAL_REQUEST_DAILY_GUARD_MINUTES + 1, 15)
    ):
        return None
    try:
        request = claim_next_request(container, now)
    except Exception as error:
        logger.warning("Manual request queue unavailable: %s", error)
        return None
    if request is None:
        return None
    request_id = str(request["request_id"])
    mode = str(request["mode"])
    season = int(request["season"])
    if request.get("resume") and _superseded_by_newer_artifact(
        container, season, str(request.get("requested_utc", ""))
    ):
        write_status(container, request_id, "completed", run_status="superseded")
        logger.info("PIPELINE_REQUEST_SUPERSEDED: id=%s (newer train published)", request_id)
        return None
    prefix = "daily:manual" if mode == "train" else f"manual-{mode}"
    window_key = f"{prefix}:{season}:{now.strftime('%Y-%m-%d-%H')}"
    logger.info(
        "PIPELINE_WINDOW_DETECTED: type=manual_request, id=%s, mode=%s, window=%s",
        request_id,
        mode,
        window_key,
    )
    try:
        result = run_model_pipeline_with_idempotency(
            settings=settings,
            season=season,
            now=now,
            container=container,
            window_key=window_key,
            force=bool(request.get("force", False)),
        )
        upload_status: dict[str, Any] = {}
        if result.get("status") == "executed":
            upload_status = _upload_pipeline_artifacts_after_execution(
                settings, result, "manual", window_key
            )
        if result.get("status") == "deferred":
            attempt = int(result.get("attempt") or 1)
            # Back in the queue: the next quiet tick resumes from the checkpoint.
            state = "queued" if attempt < MAX_TRAIN_ATTEMPTS else "failed"
            write_status(
                container,
                request_id,
                state,
                window_key=window_key,
                run_status="deferred",
                run_id=result.get("run_id"),
                attempt=attempt,
                result=result.get("result"),
            )
            logger.info(
                "PIPELINE_WINDOW_DEFERRED: type=manual_request, id=%s, attempt=%d, requeued=%s",
                request_id,
                attempt,
                state == "queued",
            )
            return {
                "window_type": "manual_request",
                "window_key": window_key,
                "request_id": request_id,
                "result": result,
            }
        write_status(
            container,
            request_id,
            "completed",
            window_key=window_key,
            run_status=result.get("status"),
            run_id=result.get("run_id") or result.get("reused_run_id"),
            result=result.get("result"),
            upload_status=upload_status,
        )
        logger.info(
            "PIPELINE_WINDOW_COMPLETED: type=manual_request, id=%s, status=%s",
            request_id,
            result.get("status"),
        )
        return {
            "window_type": "manual_request",
            "window_key": window_key,
            "request_id": request_id,
            "result": result,
            "upload_status": upload_status,
        }
    except Exception as error:
        logger.exception("PIPELINE_WINDOW_FAILED: type=manual_request, id=%s", request_id)
        try:
            write_status(container, request_id, "failed", error=str(error)[:500])
        except Exception:
            logger.warning("Could not record manual request failure", exc_info=True)
        return {
            "window_type": "manual_request",
            "window_key": window_key,
            "request_id": request_id,
            "error": str(error)[:500],
        }


def check_and_run_model_pipeline_windows(
    settings: Settings,
    now: datetime,
    container: Any,  # ContainerClient
    force: bool = False,
) -> dict[str, Any]:
    """Check for upcoming kickoff windows or daily window and run model pipeline.

    Called by 15-30 min timer. Checks:
    1. Daily pipeline window (Mon/Thu/Sat/Sun 3 AM UTC) - trains models
    2. Kickoff windows (90 min before game kickoffs) - predict-only

    Uses idempotency per window to ensure each window runs exactly once.

    Args:
        settings: Application settings
        now: Current UTC time
        container: Azure Container client
        force: Force execution even if already run

    Returns:
        Result dictionary with executed windows
    """
    season = get_current_nfl_season()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)

    executed_windows = []

    # Cold /tmp: pull live odds before schedule-driven window checks / board rebuilds.
    try:
        _hydrate_live_odds_if_needed(settings)
    except Exception as error:
        logger.warning("Failed to hydrate live odds before window check: %s", error)

    # Lean board refresh whenever any game is inside the pregame lead (default 6h),
    # so Thu/Sun/Mon boards are not left on yesterday's latest.json all afternoon.
    pregame_windows = detect_upcoming_kickoff_windows(
        now,
        season,
        raw_store,
        lead_time_minutes=PREGAME_BOARD_LEAD_TIME_MINUTES,
    )
    if pregame_windows:
        game_ids = sorted({gid for window in pregame_windows for gid in window.game_ids})
        logger.info(
            "PIPELINE_WINDOW_DETECTED: type=pregame_board, count=%d, lead_minutes=%d, "
            "games=%s, season=%d",
            len(pregame_windows),
            PREGAME_BOARD_LEAD_TIME_MINUTES,
            game_ids,
            season,
        )
        try:
            board_result = _refresh_prediction_board_lean(
                settings,
                season,
                reason=(f"pregame_lead_{PREGAME_BOARD_LEAD_TIME_MINUTES}m:{len(game_ids)}_games"),
            )
            executed_windows.append(
                {
                    "window_type": "pregame_board",
                    "window_key": f"pregame-board:{season}:{now.strftime('%Y-%m-%d-%H')}",
                    "game_ids": game_ids,
                    "result": board_result,
                }
            )
        except Exception as error:
            logger.exception("BOARD_REFRESH_LEAN failed during pregame window: %s", error)
            executed_windows.append(
                {
                    "window_type": "pregame_board",
                    "window_key": f"pregame-board:{season}:{now.strftime('%Y-%m-%d-%H')}",
                    "game_ids": game_ids,
                    "error": str(error)[:500],
                }
            )

    # Off-window freshness: after the last kickoff of a slate no pregame window fires
    # until the next game day, so latest.json went stale (>8h) and post-game prop
    # grading (which runs inside the board build) never ran. Rebuild lean when stale.
    if not pregame_windows:
        board_age = _latest_board_age_seconds(container, now)
        if board_age is not None and board_age > STALE_BOARD_MAX_AGE_SECONDS:
            logger.info(
                "PIPELINE_WINDOW_DETECTED: type=stale_board, age_seconds=%d, season=%d",
                int(board_age),
                season,
            )
            window_key = f"stale-board:{season}:{now.strftime('%Y-%m-%d-%H')}"
            try:
                board_result = _refresh_prediction_board_lean(
                    settings, season, reason=f"stale_board_{int(board_age // 60)}m"
                )
                executed_windows.append(
                    {"window_type": "stale_board", "window_key": window_key, "result": board_result}
                )
            except Exception as error:
                logger.exception("BOARD_REFRESH_LEAN failed for stale board: %s", error)
                executed_windows.append(
                    {
                        "window_type": "stale_board",
                        "window_key": window_key,
                        "error": str(error)[:500],
                    }
                )

    # Check daily window
    daily_window = get_daily_pipeline_window(now, season)
    if daily_window:
        logger.info(
            "PIPELINE_WINDOW_DETECTED: type=daily, window=%s, season=%d, now=%s",
            daily_window.window_key,
            season,
            now.isoformat(),
        )
        try:
            result = run_model_pipeline_with_idempotency(
                settings=settings,
                season=season,
                now=now,
                container=container,
                window_key=daily_window.window_key,
                force=force,
            )
            logger.info(
                "PIPELINE_WINDOW_COMPLETED: type=daily, window=%s, status=%s, predictions=%s",
                daily_window.window_key,
                result.get("status"),
                result.get("result", {}).get("prediction_count"),
            )
            executed_windows.append(
                {
                    "window_type": "daily",
                    "window_key": daily_window.window_key,
                    "result": result,
                }
            )

            # Upload pipeline artifacts to blob if window executed successfully
            if result.get("status") == "executed":
                upload_status = _upload_pipeline_artifacts_after_execution(
                    settings, result, "daily", daily_window.window_key
                )
                executed_windows[-1]["upload_status"] = upload_status
            _schedule_train_resume(container, season, now, result)
        except Exception as error:
            logger.exception(
                "PIPELINE_WINDOW_FAILED: type=daily, window=%s, error=%s",
                daily_window.window_key,
                error,
            )
            executed_windows.append(
                {
                    "window_type": "daily",
                    "window_key": daily_window.window_key,
                    "error": str(error)[:500],
                }
            )
    else:
        logger.debug(
            "PIPELINE_WINDOW_CHECK: type=daily, detected=false, weekday=%d, hour=%d, season=%d",
            now.weekday(),
            now.hour,
            season,
        )

    # Check kickoff windows
    kickoff_windows = detect_upcoming_kickoff_windows(now, season, raw_store)
    if kickoff_windows:
        logger.info(
            "PIPELINE_WINDOW_DETECTED: type=kickoff, count=%d, season=%d",
            len(kickoff_windows),
            season,
        )
        for window in kickoff_windows:
            logger.info(
                "PIPELINE_WINDOW_KICKOFF: window=%s, games=%s, kickoff=%s",
                window.window_key,
                window.game_ids,
                window.kickoff_utc.isoformat(),
            )
            try:
                # Board first (fast, Flex-safe); full predict may still stall on weather.
                try:
                    _refresh_prediction_board_lean(
                        settings,
                        season,
                        reason=f"kickoff_window:{window.window_key}",
                    )
                except Exception as board_error:
                    logger.warning(
                        "Kickoff lean board refresh failed for %s: %s",
                        window.window_key,
                        board_error,
                    )
                result = run_model_pipeline_with_idempotency(
                    settings=settings,
                    season=season,
                    now=now,
                    container=container,
                    window_key=window.window_key,
                    force=force,
                )
                logger.info(
                    "PIPELINE_WINDOW_COMPLETED: type=kickoff, window=%s, status=%s, predictions=%s",
                    window.window_key,
                    result.get("status"),
                    result.get("result", {}).get("prediction_count"),
                )
                executed_windows.append(
                    {
                        "window_type": "kickoff",
                        "window_key": window.window_key,
                        "game_ids": window.game_ids,
                        "result": result,
                    }
                )

                # Upload pipeline artifacts to blob if window executed successfully
                if result.get("status") == "executed":
                    upload_status = _upload_pipeline_artifacts_after_execution(
                        settings, result, "kickoff", window.window_key
                    )
                    executed_windows[-1]["upload_status"] = upload_status
                _schedule_train_resume(container, season, now, result)
                if result.get("status") == "deferred":
                    break  # budget spent: leave the rest of the tick to the next one
            except Exception as error:
                logger.exception(
                    "PIPELINE_WINDOW_FAILED: type=kickoff, window=%s, error=%s",
                    window.window_key,
                    error,
                )
                executed_windows.append(
                    {
                        "window_type": "kickoff",
                        "window_key": window.window_key,
                        "game_ids": window.game_ids,
                        "error": str(error)[:500],
                    }
                )
    else:
        logger.debug(
            "PIPELINE_WINDOW_CHECK: type=kickoff, detected=false, season=%d, now=%s",
            season,
            now.isoformat(),
        )

    # Manual run requests (queued by /api/pipeline/trigger) run on this timer so a
    # ~70 min run is not killed by the HTTP instance drain. Only in quiet ticks:
    # never alongside a daily/kickoff/pregame/stale-board run on this invocation.
    if container is not None and not executed_windows and not pregame_windows and not daily_window:
        manual = _run_queued_manual_request(settings, now, container)
        if manual is not None:
            executed_windows.append(manual)

    return {
        "checked_at_utc": now.isoformat(),
        "season": season,
        "windows_detected": len(executed_windows),
        "kickoff_lead_minutes": KICKOFF_LEAD_TIME_MINUTES,
        "pregame_board_lead_minutes": PREGAME_BOARD_LEAD_TIME_MINUTES,
        "windows": executed_windows,
    }


def try_acquire_distributed_lock(
    container: Any,  # ContainerClient
    lock_scope: str,
    duration_seconds: int = 300,
) -> DistributedLock | None:
    """Attempt to acquire distributed lock using blob lease.

    Args:
        container: Azure Container client
        lock_scope: Unique lock scope identifier
        duration_seconds: Lease duration

    Returns:
        Acquired DistributedLock if successful, None otherwise
    """
    lock_blob = lock_blob_name(lock_scope)

    try:
        from azure.storage.blob import BlobServiceClient

        blob_service = BlobServiceClient.from_connection_string(
            f"DefaultEndpointsProtocol=https;AccountName={container.account_name};"
        )
        lock_client = blob_service.get_blob_client(container.container_name, lock_blob)
    except Exception as error:
        logger.warning("Failed to create lock client: %s", error)
        return None

    try:
        lock = DistributedLock(lock_client, lock_scope, duration_seconds)
        lock.acquire(wait=False)
        return lock
    except LockAcquisitionError as error:
        logger.warning("Lock acquisition failed: scope=%s, error=%s", lock_scope, error)
        return None
