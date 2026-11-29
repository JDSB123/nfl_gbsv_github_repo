"""Timer-triggered pipeline orchestration with distributed locks and idempotency."""

import hashlib
import logging
import re
import time
from dataclasses import replace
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
from gbsv_nfl.logging_redact import safe_error_text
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
from gbsv_nfl.pipeline.model_pipeline import run_model_pipeline, train_checkpoint_key
from gbsv_nfl.pipeline.training_schedule import (
    SCORING_REQUEST_MODES,
    TRAINING_REQUEST_MODES,
    decoupled_training_enabled,
    stack_b_enabled,
    training_input_signature,
)
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import (
    hydrate_live_observation_store,
    open_publish_container,
    persist_data_dir,
    publishable_blob_names,
)
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.storage.train_checkpoint import (
    MAX_TRAIN_ATTEMPTS,
    TrainDeferred,
    read_checkpoint_state,
)

logger = logging.getLogger(__name__)

MAX_PUBLICATION_ATTEMPTS = 6
_PIPELINE_PUBLICATION_FILES = (
    "features.json",
    "model_quality.json",
    "predictions.json",
    "pipeline_run.json",
)
# Published when present. pipeline_run_daily.json keeps the training run's record:
# pipeline_run.json is per date and a later kickoff/predict run overwrites it, which
# made /api/pipeline/status report a stale last_daily_run (Oct 14) for a week.
_PIPELINE_OPTIONAL_FILES = ("weather_forecast.json", "pipeline_run_daily.json")


def _pipeline_artifact_payloads(
    data_dir: Path,
    summary: dict[str, Any],
    expected: dict[str, str] | None = None,
) -> dict[str, bytes]:
    """Read the exact completed bundle, rejecting missing or replaced artifacts."""
    raw_path = summary.get("pipeline_dir")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("pipeline_dir missing from computation result")
    root = data_dir.resolve()
    pipeline_dir = Path(raw_path).resolve()
    relative_dir = pipeline_dir.relative_to(root).as_posix()
    if not re.fullmatch(r"pipeline/\d{4}-\d{2}-\d{2}", relative_dir):
        raise ValueError("pipeline_dir is outside the pipeline artifact layout")
    required = {f"{relative_dir}/{name}" for name in _PIPELINE_PUBLICATION_FILES}
    optional = {
        f"{relative_dir}/{name}"
        for name in _PIPELINE_OPTIONAL_FILES
        if (root / relative_dir / name).is_file()
    }
    names = required | optional
    if expected is not None:
        allowed = {f"{relative_dir}/{name}" for name in _PIPELINE_OPTIONAL_FILES}
        if not required <= expected.keys() or set(expected) - required - allowed:
            raise ValueError("publication receipt has an incomplete artifact bundle")
        names = set(expected)
    payloads: dict[str, bytes] = {}
    for relative in sorted(names):
        path = root / relative
        if not path.resolve().is_relative_to(root):
            raise ValueError("pipeline artifact resolves outside the data directory")
        body = path.read_bytes()
        if not body:
            raise ValueError(f"empty pipeline artifact: {relative}")
        if expected is not None and hashlib.sha256(body).hexdigest() != expected[relative]:
            raise ValueError(f"pipeline artifact changed since computation: {relative}")
        payloads[relative] = body
    return payloads


def _matching_publication_bundle(settings: Settings, record: IdempotencyRecord) -> bool:
    hashes = (record.publication or {}).get("artifact_sha256")
    if not isinstance(hashes, dict) or not hashes:
        return False
    try:
        _pipeline_artifact_payloads(settings.gbsv_nfl_data_dir, record.result_summary, hashes)
    except (OSError, ValueError, TypeError):
        return False
    return True


def _upload_pipeline_artifacts_after_execution(
    settings: Settings,
    result: dict[str, Any],
    window_type: str,
    window_key: str,
    *,
    container: Any = None,
    expected_artifacts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Publish an exact computation bundle; partial uploads never mean completion."""
    client = container if container is not None else open_publish_container()
    if client is None:
        return {"status": "not_required", "reason": "no publication target configured"}
    try:
        payloads = _pipeline_artifact_payloads(
            settings.gbsv_nfl_data_dir, result.get("result", {}), expected_artifacts
        )
    except (OSError, ValueError, TypeError) as error:
        logger.error("UPLOAD_FAILED: local artifact bundle unavailable: %s", error)
        return {
            "status": "failed",
            "failure_kind": "artifact_bundle_unavailable",
            "retryable": False,
            "error": safe_error_text(error, limit=300),
        }
    try:
        # Preserve publication of current shared board/odds artifacts, but never
        # substitute another date's pipeline bundle for this computation.
        shared = [
            name
            for name in publishable_blob_names(
                settings.gbsv_nfl_data_dir, only_latest_pipeline=False
            )
            if not name.startswith("pipeline/")
        ]
        # The pipeline manifest is the completion marker and is uploaded last.
        names = shared + sorted(
            payloads, key=lambda name: (name.endswith("/pipeline_run.json"), name)
        )
        for name in names:
            body = (
                payloads[name]
                if name in payloads
                else (settings.gbsv_nfl_data_dir / name).read_bytes()
            )
            client.upload_blob(name, body)
        uploaded_count = len(names)
        logger.info(
            "PIPELINE_ARTIFACTS_UPLOADED: window=%s, type=%s, uploaded_count=%d",
            window_key,
            window_type,
            uploaded_count,
        )

        return {"status": "success", "uploaded_count": uploaded_count}
    except Exception as error:
        # Retain the successful computation so a transient upload can retry it.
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
        return {
            "status": "failed",
            "failure_kind": "upload_failed",
            "retryable": True,
            "error": safe_error_text(error, limit=200),
        }


def _publish_computation(
    settings: Settings,
    container: Any,
    tracker: IdempotencyTracker,
    record: IdempotencyRecord,
    window_key: str,
    *,
    reused: bool,
) -> dict[str, Any]:
    publication = dict(record.publication or {})
    attempt = int(publication.get("attempts", 0)) + 1
    upload = _upload_pipeline_artifacts_after_execution(
        settings,
        {"result": record.result_summary},
        "daily" if window_key.startswith("daily:") else "kickoff",
        window_key,
        container=container,
        expected_artifacts=publication.get("artifact_sha256"),
    )
    for old_failure in ("error", "failure_kind", "retryable"):
        publication.pop(old_failure, None)
    publication.update(upload)
    publication.update(attempts=attempt, updated_utc=datetime.now(UTC).isoformat())
    tracker.record_completion(replace(record, publication=publication))
    succeeded = publication["status"] == "success"
    return {
        "status": ("republished" if reused else "executed") if succeeded else "publication_failed",
        "computation_status": "reused" if reused else "completed",
        "publication_status": publication["status"],
        "run_id": record.run_id,
        "window_key": window_key,
        "idempotency_date_utc": record.key.window_start_utc.isoformat(),
        "result": record.result_summary,
        "upload_status": publication,
    }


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
            error=f"{type(error).__name__}: {safe_error_text(error, limit=500)}",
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
    idempotency_date: datetime | None = None,
) -> dict[str, Any]:
    """Compute once, then publish with separately persisted retry state.

    Args:
        settings: Application settings
        season: NFL season
        now: Current UTC time
        container: Azure Container client for idempotency storage
        window_key: Unique window identifier (kickoff or daily)
        force: Bypass idempotency check (explicit override, logged)
        idempotency_date: Original window date when a queued retry crosses midnight.

    Returns:
        Result dictionary with status and pipeline summary
    """
    # Idempotency check: avoid duplicate pipeline runs for same window
    idempotency_key = model_pipeline_key(
        season=season,
        run_date=idempotency_date or now,
        window_key=window_key,
        train_min_season=2018,  # Default constant
        weather_limit=3,
    )

    tracker = IdempotencyTracker(container, data_dir=settings.gbsv_nfl_data_dir)
    existing = tracker.check_existing(idempotency_key, force=force)

    previous_publication_attempts = 0
    if existing is not None:
        publication = existing.publication or {}
        previous_publication_attempts = int(publication.get("attempts", 0))
        published = publication.get("status") == "success"
        if not published and container is not None:
            if previous_publication_attempts >= MAX_PUBLICATION_ATTEMPTS:
                return {
                    "status": "publication_failed",
                    "computation_status": "reused",
                    "publication_status": "failed",
                    "run_id": existing.run_id,
                    "window_key": window_key,
                    "idempotency_date_utc": existing.key.window_start_utc.isoformat(),
                    "result": existing.result_summary,
                    "upload_status": {**publication, "retryable": False, "status": "failed"},
                }
            if _matching_publication_bundle(settings, existing):
                return _publish_computation(
                    settings, container, tracker, existing, window_key, reused=True
                )
            # A cold worker, overwritten date directory, or legacy receipt has
            # no proof of the original bundle. Recompute instead of claiming an
            # idempotent completion or uploading unrelated latest artifacts.
            logger.warning(
                "Publication bundle missing or changed; recomputing window=%s run_id=%s",
                window_key,
                existing.run_id,
            )
        else:
            logger.info(
                "Idempotent model pipeline: reusing run_id=%s, completed_at=%s, window=%s",
                existing.run_id,
                existing.completed_utc.isoformat(),
                window_key,
            )
            return {
                "status": "idempotent",
                "computation_status": "reused",
                "publication_status": "success" if published else "not_required",
                "reused_run_id": existing.run_id,
                "original_completion_utc": existing.completed_utc.isoformat(),
                "window_key": window_key,
                "idempotency_date_utc": existing.key.window_start_utc.isoformat(),
                "result": existing.result_summary,
                "upload_status": publication
                if published
                else {"status": "not_required", "reason": "no publication target configured"},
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
            live_board_clock=True,
        )

        result_summary = {
            "pipeline_dir": result["pipeline_dir"],
            "dataset_row_count": result["dataset_row_count"],
            "prediction_count": result["prediction_count"],
            "model_quality": result["model_quality"],
        }

        publication = {
            "status": "not_required" if container is None else "pending",
            "attempts": previous_publication_attempts,
        }
        if container is None:
            publication["reason"] = "no publication target configured"
        else:
            try:
                _pipeline_artifact_payloads(settings.gbsv_nfl_data_dir, result_summary)
                try:
                    write_snapshot(
                        settings.gbsv_nfl_data_dir,
                        Path(result_summary["pipeline_dir"]),
                        datetime.now(UTC),
                    )
                except Exception as error:
                    logger.warning("weather forecast snapshot failed: %s", error)
                publication["artifact_sha256"] = {
                    name: hashlib.sha256(body).hexdigest()
                    for name, body in _pipeline_artifact_payloads(
                        settings.gbsv_nfl_data_dir, result_summary
                    ).items()
                }
            except (OSError, ValueError, TypeError) as error:
                publication["artifact_sha256"] = {}
                publication["error"] = safe_error_text(error, limit=300)

        # This records computation success only. Hosted completion additionally
        # requires a successful publication receipt written below.
        record = IdempotencyRecord(
            key=idempotency_key,
            run_id=run_id,
            started_utc=now,
            completed_utc=datetime.now(UTC),
            success=True,
            result_summary=result_summary,
            publication=publication,
        )
        tracker.record_completion(record)

        logger.info(
            "Model pipeline complete: run_id=%s, window=%s, predictions=%d, quality=%s",
            run_id,
            window_key,
            result["prediction_count"],
            result["model_quality"],
        )

        if container is not None:
            return _publish_computation(
                settings, container, tracker, record, window_key, reused=False
            )
        return {
            "status": "executed",
            "computation_status": "completed",
            "publication_status": "not_required",
            "run_id": run_id,
            "window_key": window_key,
            "idempotency_date_utc": record.key.window_start_utc.isoformat(),
            "result": result_summary,
            "upload_status": publication,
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
            error=f"{type(error).__name__}: {safe_error_text(error, limit=500)}",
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


def _latest_board_missing(container: Any) -> bool:
    """True only when storage confirms predictions/latest.json does not exist (a read
    failure is unknown, not missing, and returns False)."""
    if container is None:
        return False
    try:
        return not bool(container.get_blob_client(LATEST_BOARD_BLOB).exists())
    except Exception as error:
        logger.warning("Could not check whether the latest board exists: %s", error)
        return False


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


def _run_refresh_slot(
    settings: Settings, season: int, now: datetime, container: Any, raw_store: RawObjectStore
) -> dict[str, Any] | None:
    """2-hourly daytime predict refresh (injuries, weather, predictions, board). Never raises."""
    from gbsv_nfl.pipeline.refresh_schedule import refresh_slot

    try:
        records = NflverseSchedules(raw_store).fetch(season).records
        window_key = refresh_slot(now, records, season)
    except Exception as error:
        logger.warning("REFRESH_SLOT check failed: %s", safe_error_text(error))
        return None
    if window_key is None:
        return None
    # Visual Crossing quota: cap venues per refresh (soonest first, 8-day horizon).
    limited = settings.model_copy(
        update={
            "weather_venue_limit": settings.weather_venue_limit
            or settings.weather_venue_limit_per_run
        }
    )
    logger.info("PIPELINE_WINDOW_DETECTED: type=refresh, window=%s", window_key)
    try:
        result = run_model_pipeline_with_idempotency(
            settings=limited,
            season=season,
            now=now,
            container=container,
            window_key=window_key,
            force=False,
        )
        logger.info(
            "PIPELINE_WINDOW_COMPLETED: type=refresh, window=%s, status=%s",
            window_key,
            result.get("status"),
        )
        # A refresh predict bootstraps a train when the cached model is unusable; if
        # that train hits its budget it must resume like a kickoff/daily train does.
        resume = _schedule_train_resume(container, season, now, result)
        _schedule_publication_retry(container, season, now, result)
        out: dict[str, Any] = {
            "window_type": "refresh",
            "window_key": window_key,
            "result": result,
        }
        if resume is not None:
            out["train_resume_request_id"] = resume.get("request_id")
        return out
    except Exception as error:
        logger.exception("PIPELINE_WINDOW_FAILED: type=refresh, window=%s", window_key)
        return {
            "window_type": "refresh",
            "window_key": window_key,
            "error": safe_error_text(error, limit=500),
        }


def _queue_postgame_train(
    season: int, now: datetime, container: Any, raw_store: RawObjectStore
) -> dict[str, Any] | None:
    """Queue one train request once a game day's final scores are in. Never raises."""
    import json

    from gbsv_nfl.pipeline.model_artifacts import latest_blob_manifest
    from gbsv_nfl.pipeline.refresh_schedule import completed_slate_needing_train, postgame_marker
    from gbsv_nfl.pipeline.run_requests import enqueue_request, has_queued_request

    try:
        records = NflverseSchedules(raw_store).fetch(season).records
        manifest = latest_blob_manifest(container, season) or {}
        trained_raw = manifest.get("trained_at_utc")
        trained = datetime.fromisoformat(str(trained_raw)) if trained_raw else None
        day = completed_slate_needing_train(now, records, trained)
        if day is None:
            return None
        marker = postgame_marker(season, day)
        if container.download_blob(marker) is not None:
            return None
        if has_queued_request(container, mode="train", season=season):
            return None
        request = enqueue_request(container, mode="train", season=season, force=False, now=now)
        container.upload_blob(
            marker,
            json.dumps({"slate_ct": day.isoformat(), "request_id": request["request_id"]}).encode(),
        )
        logger.info("POSTGAME_TRAIN_QUEUED: slate=%s id=%s", day, request["request_id"])
        return request
    except Exception as error:
        logger.warning("POSTGAME_TRAIN check failed: %s", safe_error_text(error))
        return None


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


def _schedule_publication_retry(
    container: Any, season: int, now: datetime, result: dict[str, Any]
) -> dict[str, Any] | None:
    """Keep a failed scheduled upload retryable after its original window closes."""
    from gbsv_nfl.pipeline.run_requests import enqueue_request, has_queued_request

    upload = result.get("upload_status") or {}
    if (
        container is None
        or result.get("status") != "publication_failed"
        or not upload.get("retryable")
        or int(upload.get("attempts", 0)) >= MAX_PUBLICATION_ATTEMPTS
    ):
        return None
    window_key = str(result["window_key"])
    mode = "train" if window_key.startswith("daily:") else "predict"
    try:
        if has_queued_request(container, mode=mode, season=season, window_key=window_key):
            return None
        return enqueue_request(
            container,
            mode=mode,
            season=season,
            force=False,
            now=now,
            window_key=window_key,
            idempotency_date=datetime.fromisoformat(str(result["idempotency_date_utc"])),
            publication_retry=True,
        )
    except Exception as error:
        logger.warning("Could not queue publication retry: %s", error)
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
    settings: Settings,
    now: datetime,
    container: Any,
    *,
    modes: frozenset[str] | None = None,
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
        request = (
            claim_next_request(container, now)
            if modes is None
            else claim_next_request(container, now, modes=modes)
        )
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
    window_key = str(request.get("window_key") or f"{prefix}:{season}:{request_id}")
    idempotency_date = datetime.fromisoformat(
        str(request.get("idempotency_date_utc") or request["requested_utc"])
    )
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
            force=bool(request.get("force", False))
            and not bool(request.get("publication_retry") or request.get("_publication_attempt")),
            idempotency_date=idempotency_date,
        )
        upload_status = result.get("upload_status") or {}
        if result.get("status") == "publication_failed":
            attempt = int(upload_status.get("attempts", 0))
            retry = bool(upload_status.get("retryable")) and attempt < MAX_PUBLICATION_ATTEMPTS
            write_status(
                container,
                request_id,
                "queued" if retry else "failed",
                window_key=window_key,
                run_status="publication_failed",
                computation_status=result.get("computation_status"),
                run_id=result.get("run_id"),
                publication_attempts=attempt,
                upload_status=upload_status,
            )
            return {
                "window_type": "manual_request",
                "window_key": window_key,
                "request_id": request_id,
                "result": result,
                "upload_status": upload_status,
            }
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
            write_status(container, request_id, "failed", error=safe_error_text(error, limit=500))
        except Exception:
            logger.warning("Could not record manual request failure", exc_info=True)
        return {
            "window_type": "manual_request",
            "window_key": window_key,
            "request_id": request_id,
            "error": safe_error_text(error, limit=500),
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
                    "error": safe_error_text(error, limit=500),
                }
            )

    # Off-window freshness: after the last kickoff of a slate no pregame window fires
    # until the next game day, so latest.json went stale (>8h) and post-game prop
    # grading (which runs inside the board build) never ran. Rebuild lean when stale.
    if not pregame_windows:
        board_age = _latest_board_age_seconds(container, now)
        board_missing = board_age is None and _latest_board_missing(container)
        if board_missing or (board_age is not None and board_age > STALE_BOARD_MAX_AGE_SECONDS):
            logger.info(
                "PIPELINE_WINDOW_DETECTED: type=stale_board, age_seconds=%s, season=%d",
                "missing" if board_age is None else int(board_age),
                season,
            )
            window_key = f"stale-board:{season}:{now.strftime('%Y-%m-%d-%H')}"
            try:
                board_result = _refresh_prediction_board_lean(
                    settings,
                    season,
                    reason=(
                        "missing_board"
                        if board_age is None
                        else f"stale_board_{int(board_age // 60)}m"
                    ),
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
                        "error": safe_error_text(error, limit=500),
                    }
                )

    if not stack_b_enabled():
        # Stack B retired: the board work above (6 h pregame refresh, which covers every
        # 90 min kickoff window, and the stale/missing-board refresh) is the whole scoring
        # tick. No daily/kickoff/refresh pipeline run, train queueing or queued
        # train/predict request runs. GBSV_NFL_STACK_B_ENABLED=true restores them.
        if container is not None:
            from gbsv_nfl.pipeline.run_requests import reject_queued_requests

            try:
                rejected = reject_queued_requests(
                    container,
                    reason="Stack B retired (GBSV_NFL_STACK_B_ENABLED is not true)",
                )
                if rejected:
                    logger.warning("PIPELINE_REQUESTS_REJECTED: stack_b_disabled ids=%s", rejected)
            except Exception as error:
                logger.warning("Could not reject queued pipeline requests: %s", error)
        failed = [w for w in executed_windows if w.get("error")]
        if failed:
            # The board is now the only output: a failed refresh must fail the tick so the
            # timer-failure alert fires instead of the board silently going stale.
            raise RuntimeError(
                "board refresh failed: "
                + "; ".join(f"{w['window_type']}: {w['error']}" for w in failed)
            )
        return {
            "checked_at_utc": now.isoformat(),
            "season": season,
            "windows_detected": len(executed_windows),
            "kickoff_lead_minutes": KICKOFF_LEAD_TIME_MINUTES,
            "pregame_board_lead_minutes": PREGAME_BOARD_LEAD_TIME_MINUTES,
            "stack_b": "disabled",
            "windows": executed_windows,
        }

    decoupled = decoupled_training_enabled()
    if decoupled and container is not None:
        _queue_train_if_artifact_stale(container, season, now)

    # Check daily window (decoupled: model_train_timer owns training windows)
    daily_window = None if decoupled else get_daily_pipeline_window(now, season)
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

            executed_windows[-1]["upload_status"] = result.get("upload_status", {})
            _schedule_train_resume(container, season, now, result)
            _schedule_publication_retry(container, season, now, result)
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
                    "error": safe_error_text(error, limit=500),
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

                executed_windows[-1]["upload_status"] = result.get("upload_status", {})
                _schedule_train_resume(container, season, now, result)
                _schedule_publication_retry(container, season, now, result)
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
                        "error": safe_error_text(error, limit=500),
                    }
                )
    else:
        logger.debug(
            "PIPELINE_WINDOW_CHECK: type=kickoff, detected=false, season=%d, now=%s",
            season,
            now.isoformat(),
        )

    kickoff_ran = any(w.get("window_type") in {"kickoff", "daily"} for w in executed_windows)
    if container is not None and not daily_window and not kickoff_ran:
        refresh = _run_refresh_slot(settings, season, now, container, raw_store)
        if refresh is not None:
            executed_windows.append(refresh)
    if container is not None:
        _queue_postgame_train(season, now, container, raw_store)

    # Manual run requests (queued by /api/pipeline/trigger) run on this timer so a
    # ~70 min run is not killed by the HTTP instance drain. Only in quiet ticks:
    # never alongside a daily/kickoff/pregame/stale-board run on this invocation.
    if container is not None and not executed_windows and not pregame_windows and not daily_window:
        manual = _run_queued_manual_request(
            settings, now, container, modes=SCORING_REQUEST_MODES if decoupled else None
        )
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


def _queue_train_if_artifact_stale(
    container: Any, season: int, now: datetime
) -> dict[str, Any] | None:
    """Scoring side of the split: request a train when the cached model is unusable.

    The scoring timer then keeps serving the last-good artifact (flagged stale) and
    ``model_train_timer`` retrains. No manifest at all is left to the bootstrap path.
    Never raises.
    """
    from gbsv_nfl.pipeline.model_artifacts import MAX_ARTIFACT_AGE, latest_blob_manifest
    from gbsv_nfl.pipeline.run_requests import enqueue_request, has_queued_request

    try:
        manifest = latest_blob_manifest(container, season)
        if manifest is None:
            return None
        reason = None
        if manifest.get("model_code_fingerprint") != model_code_fingerprint():
            reason = "model code fingerprint mismatch"
        else:
            trained = datetime.fromisoformat(str(manifest.get("trained_at_utc")))
            if trained.tzinfo is None or now - trained > MAX_ARTIFACT_AGE:
                reason = "artifact too old"
        if reason is None:
            return None
        if has_queued_request(container, mode="train", season=season):
            return None
        request = enqueue_request(container, mode="train", season=season, force=False, now=now)
        logger.warning(
            "TRAIN_REQUEST_QUEUED_STALE_ARTIFACT: season=%d reason=%s id=%s",
            season,
            reason,
            request.get("request_id"),
        )
        return request
    except Exception as error:
        logger.warning("Stale-artifact train check failed: %s", safe_error_text(error))
        return None


SKIP_TRAIN_MAX_ARTIFACT_AGE = timedelta(hours=24)


def train_inputs_unchanged(
    container: Any, season: int, now: datetime, raw_store: RawObjectStore
) -> bool:
    """True when the last completed train used the same inputs and is still current.

    Reuses ``predictions-cache/v2/season-<s>/train-checkpoint/state.json``: same
    checkpoint key (model code fingerprint, input policy, train window), same set of
    final scores, and a current-code artifact younger than 24 h. Never raises.
    """
    from gbsv_nfl.models.baseline import DEFAULT_TRAIN_MIN_SEASON
    from gbsv_nfl.pipeline.model_artifacts import latest_blob_manifest

    try:
        state = read_checkpoint_state(container, season)
        if not state or not state.get("completed") or not state.get("input_signature"):
            return False
        key = train_checkpoint_key(season, DEFAULT_TRAIN_MIN_SEASON, False)
        if state.get("key") != key:
            return False
        manifest = latest_blob_manifest(container, season) or {}
        if manifest.get("model_code_fingerprint") != model_code_fingerprint():
            return False
        trained = datetime.fromisoformat(str(manifest.get("trained_at_utc")))
        if trained.tzinfo is None or not (
            timedelta(0) <= now - trained <= SKIP_TRAIN_MAX_ARTIFACT_AGE
        ):
            return False
        records = NflverseSchedules(raw_store).fetch(season).records
        return bool(state["input_signature"] == training_input_signature(key, records))
    except Exception as error:
        logger.warning("Train input check failed (training anyway): %s", safe_error_text(error))
        return False


def check_and_run_model_training(
    settings: Settings,
    now: datetime,
    container: Any,
) -> dict[str, Any]:
    """``model_train_timer`` body: daily train window, then one queued train request.

    Runs under its own ``model-train`` lease so the 15-minute scoring timer is never
    blocked by a 35-45 minute train. Deferred trains are re-queued and resume from the
    blob train checkpoint on the next hourly tick.
    """
    season = get_current_nfl_season()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    executed: list[dict[str, Any]] = []
    started = time.monotonic()

    daily_window = get_daily_pipeline_window(now, season)
    if daily_window is not None:
        logger.info("PIPELINE_WINDOW_DETECTED: type=daily, window=%s", daily_window.window_key)
        if train_inputs_unchanged(container, season, now, raw_store):
            logger.info(
                "TRAIN_SKIPPED_INPUTS_UNCHANGED: window=%s (checkpoint signature match)",
                daily_window.window_key,
            )
            executed.append(
                {
                    "window_type": "daily",
                    "window_key": daily_window.window_key,
                    "status": "skipped_inputs_unchanged",
                }
            )
        else:
            try:
                result = run_model_pipeline_with_idempotency(
                    settings=settings,
                    season=season,
                    now=now,
                    container=container,
                    window_key=daily_window.window_key,
                    force=False,
                )
                logger.info(
                    "PIPELINE_WINDOW_COMPLETED: type=daily, window=%s, status=%s",
                    daily_window.window_key,
                    result.get("status"),
                )
                executed.append(
                    {
                        "window_type": "daily",
                        "window_key": daily_window.window_key,
                        "result": result,
                    }
                )
                _schedule_train_resume(container, season, now, result)
                _schedule_publication_retry(container, season, now, result)
            except Exception as error:
                logger.exception(
                    "PIPELINE_WINDOW_FAILED: type=daily, window=%s", daily_window.window_key
                )
                executed.append(
                    {
                        "window_type": "daily",
                        "window_key": daily_window.window_key,
                        "error": safe_error_text(error, limit=500),
                    }
                )

    if not executed:
        _skip_unchanged_train_requests(container, season, now, raw_store)
        manual = _run_queued_manual_request(
            settings, now, container, modes=TRAINING_REQUEST_MODES
        )
        if manual is not None:
            executed.append(manual)

    return {
        "checked_at_utc": now.isoformat(),
        "season": season,
        "windows_detected": len(executed),
        "elapsed_s": round(time.monotonic() - started, 1),
        "windows": executed,
    }


def _skip_unchanged_train_requests(
    container: Any, season: int, now: datetime, raw_store: RawObjectStore
) -> int:
    """Complete queued non-forced, non-resume train requests whose inputs are unchanged."""
    from gbsv_nfl.pipeline.run_requests import (
        PENDING,
        _list,
        _read,
        get_request_status,
        write_status,
    )

    skipped = 0
    try:
        names = _list(container, PENDING)
    except Exception:
        return 0
    unchanged: bool | None = None
    for name in names:
        request = _read(container, name)
        if (
            request is None
            or request.get("mode") != "train"
            or int(request.get("season", 0)) != season
            or request.get("force")
            or request.get("resume")
            or request.get("publication_retry")
        ):
            continue
        request_id = str(request["request_id"])
        status = get_request_status(container, request_id) or {}
        if status.get("state") not in (None, "queued"):
            continue
        if unchanged is None:
            unchanged = train_inputs_unchanged(container, season, now, raw_store)
        if not unchanged:
            return skipped
        write_status(container, request_id, "completed", run_status="skipped_inputs_unchanged")
        logger.info("TRAIN_SKIPPED_INPUTS_UNCHANGED: request=%s", request_id)
        skipped += 1
    return skipped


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
