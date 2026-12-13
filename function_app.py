"""Azure Functions HTTP and timer triggers for NFL GBSV production serving.

CONCURRENCY & IDEMPOTENCY:
- Timer triggers use distributed blob leases to prevent duplicate concurrent runs
- Odds capture and model pipelines check idempotency keys before spending quota
- Manual triggers during scheduled runs return existing result or 409 Conflict
- force=true query parameter explicitly bypasses idempotency (logged to App Insights)
"""

import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import azure.functions as func
from pydantic import SecretStr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gbsv_nfl.domain.markets import EXPECTED_CELLS, EXPECTED_CELLS_PER_GAME
from gbsv_nfl.domain.models import (
    AvailabilityStatus,
    DecisionStatus,
    MarketState,
    complete_market_states,
)
from gbsv_nfl.evaluation.picks import (
    DEFAULT_LOOKAHEAD_HOURS,
    build_today_pick_card,
    live_pick_entries,
    live_pick_summary,
)
from gbsv_nfl.evaluation.quote_history import SharedLatestQuoteReads
from gbsv_nfl.evaluation.readiness_strict import (
    DEFAULT_REQUIRED_1H_TARGETS,
    DEFAULT_REQUIRED_1Q_TARGETS,
    DEFAULT_REQUIRED_FG_TARGETS,
    ReadinessReport,
    ReadinessThresholds,
    evaluate_readiness,
    parse_required_targets_csv,
)
from gbsv_nfl.evaluation.snapshot_serving import serve_pick_card
from gbsv_nfl.evaluation.stats_card_source import (
    BoardSnapshot,
    board_snapshot_mismatch,
    load_board_snapshot,
)

# Install log redaction unconditionally at module import to prevent secrets
# from appearing in logs, especially API keys from HTTP requests
from gbsv_nfl.logging_redact import install_log_redaction, redact_any, safe_error_text
from gbsv_nfl.pipeline.board import load_latest_board, public_board_view, run_prediction_board
from gbsv_nfl.release_metadata import load_release_metadata
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import (
    BlobContainer,
    blob_persistence_configured,
    hydrate_data_dir,
    hydrate_latest_board,
    open_container,
    persist_data_dir,
)
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.telemetry import configure_telemetry, record_model_run_duration

install_log_redaction()

# Every model writer shares one renewable lease, including the lean deployment
# refresh. Window-specific idempotency keys remain independent of this lock.
MODEL_PIPELINE_LOCK_SCOPE = "model-pipeline"

# Azure Monitor OpenTelemetry (replaces the retired OpenCensus exporter, whose
# transport.py raised a SyntaxWarning on every cold start under Python 3.12+).
# Functions already ships worker logs to Application Insights, so OpenTelemetry
# exports only traces/dependencies/metrics plus the dedicated ``gbsv_nfl.otel``
# logger (no duplicate trace rows). See gbsv_nfl.telemetry.configure_telemetry.
configure_telemetry()

install_log_redaction()  # Include handlers installed by telemetry above.

# The Azure SDK logs every blob/identity request and response header at INFO. Through the
# Functions host those become trace rows (dozens per ledger download), so adaptive sampling
# drops real application traces such as POST_GAME_PERIOD_GRADING. The batch jobs already
# quiet these loggers (gbsv_nfl.batch_job); do the same here. Warnings and errors still flow.
NOISY_SDK_LOGGERS = (
    "azure.core.pipeline.policies.http_logging_policy",
    "azure.identity",
)
for _noisy in NOISY_SDK_LOGGERS:
    logging.getLogger(_noisy).setLevel(logging.WARNING)

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)
logger = logging.getLogger(__name__)


@app.timer_trigger(
    schedule="0 0 * * * *",  # Hourly (owner request 2026-10-12; was every 15 minutes)
    arg_name="timer",
    run_on_startup=False,
    use_monitor=False,
)
def scheduled_odds_ingestion(timer: func.TimerRequest) -> None:
    """Hourly scheduled odds ingestion (only captures when configured windows match).

    Pregame freshness is kept by ``model_pipeline_timer``, which forces a capture right
    before the T-6h and T-90min board refreshes and at the closing checkpoint.
    """
    _run_scheduled_odds_ingestion(past_due=timer.past_due)


FORCED_ODDS_LOCK_WAIT_SECONDS = 180


def _run_scheduled_odds_ingestion(
    *, force_reason: str | None = None, past_due: bool = False
) -> None:
    """Scheduled odds ingestion body shared by the hourly timer and pregame checkpoints.
    All skips are logged explicitly; quota is budgeted and monitored.

    Uses a store-level lock with renewable lease to prevent concurrent writes.
    The lease is renewed automatically by a background thread and is guaranteed
    to be released in the finally block. Stale locks (heartbeat > 5 min old)
    are detected and broken automatically.
    """
    from gbsv_nfl.concurrency.locks import (
        DistributedLock,
        LockAcquisitionError,
        lock_blob_name,
    )
    from gbsv_nfl.ingestion.timer_functions import odds_timer_handler
    from gbsv_nfl.storage.blob_sync import (
        blob_persistence_configured,
        open_container,
        persist_data_dir,
    )

    settings = Settings()
    # SQL is authoritative and must fail closed; SQLite/dual keep ETag protection.
    uses_sqlite_store = settings.store_backend.lower() != "sql"

    # Acquire store-level lock for the entire operation
    container = open_container()
    if container is not None:
        import os

        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112
        container_name = settings.gbsv_nfl_blob_container or "gbsv-nfl-data"
        client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112

        credential = (
            DefaultAzureCredential(managed_identity_client_id=client_id)
            if client_id
            else DefaultAzureCredential()
        )
        blob_service = BlobServiceClient(
            account_url=f"https://{account}.blob.core.windows.net",
            credential=credential,
        )
        lock_blob = blob_service.get_blob_client(
            container_name,
            lock_blob_name("observation-store-timer"),
        )

        lock = DistributedLock(lock_blob, "observation-store-timer", duration_seconds=60)
        try:
            # Pregame checkpoints (T-6h/T-90m/close) must not be skipped when the hourly
            # pull holds the lock (both fire at :00): wait up to ~3 min for it.
            if force_reason is not None:
                lock.acquire(wait=True, wait_timeout_seconds=FORCED_ODDS_LOCK_WAIT_SECONDS)
            else:
                lock.acquire(wait=False)
        except LockAcquisitionError as error:
            logger.warning("Scheduled odds ingestion skipped: lock held: %s", error)
            if past_due:
                logger.warning("Timer is running past due")
            return
    else:
        lock = None

    try:
        # Download current observation store with ETag before capture
        store_etag = None
        store_downloaded_size = 0
        if container is not None and uses_sqlite_store:
            store_blob_name = "silver/odds_observations.sqlite3"
            try:
                result_tuple = container.download_blob_with_etag_streaming(store_blob_name)
                if result_tuple:
                    store_etag, store_downloaded_size = result_tuple
                    logger.info(
                        "Downloaded observation store before capture: %d bytes, etag=%s",
                        store_downloaded_size,
                        store_etag[:16] if store_etag else "none",
                    )
                else:
                    logger.info("Observation store blob does not exist; will create new")
            except Exception as error:
                logger.error(
                    "Failed to download observation store (not a 404): %s; "
                    "aborting capture to prevent data loss",
                    error,
                )
                return

        result = odds_timer_handler(force_reason=force_reason)
        logger.info("Scheduled odds ingestion result: %s", json.dumps(result, indent=2))

        # Write captured observations back to blob storage with ETag check
        if blob_persistence_configured() and result.get("captured") is not None:
            from gbsv_nfl.storage.blob_sync import persist_observation_store_with_etag

            try:
                if uses_sqlite_store:
                    # Use ETag-based conditional upload if we downloaded with an ETag
                    persist_observation_store_with_etag(
                        settings.gbsv_nfl_data_dir,
                        container,
                        expected_etag=store_etag,
                        baseline_size_bytes=store_downloaded_size,
                    )
                # Also persist other files (raw payloads, etc.) - store is handled separately above
                persisted_count = persist_data_dir(settings.gbsv_nfl_data_dir, container)
                logger.info("Persisted %d additional blobs after odds capture", persisted_count)
            except Exception as error:
                logger.exception(
                    "Failed to persist odds capture to blob: %s: %s",
                    type(error).__name__,
                    safe_error_text(error),
                )
                # Re-raise to prevent silent data loss
                raise

        if past_due:
            logger.warning("Timer is running past due")
    finally:
        if lock is not None:
            lock.release()

    # Hourly capture landed: rebuild the board so the card's displayed quotes match the
    # newest snapshots. Forced pregame captures are followed by model_pipeline_timer's own
    # refresh, so only the plain hourly pull triggers this.
    if force_reason is None and result.get("captured") is not None and container is not None:
        _board_refresh_after_capture(settings, container)


def _board_refresh_after_capture(settings: Settings, container: Any) -> dict[str, Any]:
    """Board-only rebuild under the model-pipeline lease; never raises, never waits.

    A held lease (a running train/predict or another board build) skips the rebuild so
    in-progress pipeline work is never disrupted; the card still serves the previous
    board's quotes unless a newer snapshot moved them materially.
    """
    from gbsv_nfl.concurrency.locks import DistributedLock, LockAcquisitionError, lock_blob_name
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.pipeline.timers import _refresh_prediction_board_lean

    try:
        lock = DistributedLock(
            cast(Any, container.get_blob_client(lock_blob_name(MODEL_PIPELINE_LOCK_SCOPE))),
            MODEL_PIPELINE_LOCK_SCOPE,
            duration_seconds=60,
        )
        lock.acquire(wait=False)
    except LockAcquisitionError as error:
        logger.info("POST_CAPTURE_BOARD_REFRESH skipped: model pipeline lock held: %s", error)
        return {"status": "skipped", "reason": "lock_held"}
    except Exception as error:
        logger.warning("POST_CAPTURE_BOARD_REFRESH skipped: lock unavailable: %s", error)
        return {"status": "skipped", "reason": "lock_unavailable"}
    try:
        result = _refresh_prediction_board_lean(
            settings, get_current_nfl_season(), reason="post_hourly_odds_capture"
        )
        logger.info("POST_CAPTURE_BOARD_REFRESH: run_id=%s", result.get("run_id"))
        return result
    except Exception as error:
        logger.exception("POST_CAPTURE_BOARD_REFRESH failed: %s", safe_error_text(error))
        return {"status": "failed", "error": safe_error_text(error, limit=200)}
    finally:
        lock.release()


_DATA_UPLOAD_BLOB_PATTERN = re.compile(
    r"^(silver/odds_observations\.sqlite3|pipeline/\d{4}-\d{2}-\d{2}/"
    r"(features|model_quality|predictions|pipeline_run|weather_forecast)\.json)$"
)


def _is_configured(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value())


def _json_response(payload: dict[str, Any], status_code: int = 200) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps(redact_any(payload), separators=(",", ":"), allow_nan=False),
        status_code=status_code,
        mimetype="application/json",
    )


def _staking_policy(settings: Settings) -> str:
    del settings
    return "PASS"


@app.route(route="api/health", methods=["GET"])
def health(req: func.HttpRequest) -> func.HttpResponse:
    """Return a secret-safe readiness response without probing paid providers."""
    del req
    settings = Settings()
    providers = {
        "the_odds_api": (
            "configured" if _is_configured(settings.the_odds_api_key) else "not_configured"
        ),
        "virtual_crossing": (
            "configured" if _is_configured(settings.virtual_crossing_api_key) else "not_configured"
        ),
    }
    logger.info("Health request completed; expected_cells=%d", EXPECTED_CELLS_PER_GAME)
    return _json_response(
        {
            "status": "alive",
            "serving_readiness": "not_evaluated",
            "service": "gbsv-nfl",
            "environment": settings.gbsv_nfl_env,
            "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
            "production_fetch": "/fetch/nfl",
            "providers": providers,
            "release": load_release_metadata(),
        }
    )


@app.route(route="api/pipeline/status", methods=["GET"])
def pipeline_status(req: func.HttpRequest) -> func.HttpResponse:
    """Return last pipeline run per mode (daily/kickoff) from local and blob manifests."""
    del req
    from gbsv_nfl.pipeline.run_status import collect_pipeline_status
    from gbsv_nfl.storage.blob_sync import open_container

    settings = Settings()
    try:
        container = open_container()
    except Exception as error:  # status must still answer from local runs
        logger.warning("pipeline status: blob unavailable: %s", error)
        container = None
    return _json_response(collect_pipeline_status(settings.gbsv_nfl_data_dir, container))


@app.route(route="api/scope", methods=["GET"])
def scope(req: func.HttpRequest) -> func.HttpResponse:
    """Return all and only the immutable 15 segment-market cells."""
    del req
    cells = [
        {"segment": cell.segment.value, "market": cell.market.value} for cell in EXPECTED_CELLS
    ]
    return _json_response({"league": "NFL", "count": len(cells), "cells": cells})


@app.route(route="api/predictions", methods=["GET"])
def predictions(req: func.HttpRequest) -> func.HttpResponse:
    """Return the latest hosted board view without capturing paid odds."""
    del req
    return _prediction_board_response()


@app.route(route="api/nfl", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def nfl_api(req: func.HttpRequest) -> func.HttpResponse:
    """Dashboard-safe NFL board alias. Does not capture paid odds."""
    del req
    return _cached_board_response()


_BOARD_CACHE_TTL_SECONDS = 60.0
_board_cache_lock = threading.Lock()
_board_cache: tuple[float, int, bytes, str] | None = None


def _cached_board_response() -> func.HttpResponse:
    """Serve the board from a short per-worker cache (latest.json changes ~hourly).

    Each uncached call re-acquires an MI token, downloads ~1 MB and re-renders,
    which showed up as multi-second /api/nfl latency under concurrent polling.
    """
    global _board_cache
    with _board_cache_lock:
        cached = _board_cache
        if cached is not None and time.monotonic() - cached[0] < _BOARD_CACHE_TTL_SECONDS:
            return func.HttpResponse(body=cached[2], status_code=cached[1], mimetype=cached[3])
        response = _prediction_board_response()
        if response.status_code == 200:
            _board_cache = (
                time.monotonic(),
                response.status_code,
                response.get_body(),
                response.mimetype or "application/json",
            )
        return response


def _prediction_board_response() -> func.HttpResponse:
    settings = Settings()
    staking_policy = _staking_policy(settings)
    try:
        hydrated = hydrate_latest_board(settings.gbsv_nfl_data_dir)
        if blob_persistence_configured() and not hydrated:
            return _json_response(
                {
                    "status": "UNAVAILABLE",
                    "staking_policy": staking_policy,
                    "production_fetch": "/fetch/nfl",
                    "reason": "configured board blob was not found",
                },
                status_code=503,
            )
        board = load_latest_board(settings.gbsv_nfl_data_dir)
    except Exception as error:
        logger.exception(
            "Hosted prediction board hydration failed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        return _json_response(
            {
                "status": "UNAVAILABLE",
                "staking_policy": staking_policy,
                "production_fetch": "/fetch/nfl",
                "reason": f"latest board hydration failed: {type(error).__name__}",
            },
            status_code=503,
        )

    if board is None:
        return _json_response(
            {
                "status": "UNAVAILABLE",
                "staking_policy": staking_policy,
                "production_fetch": "/fetch/nfl",
                "reason": "latest board artifact not found",
            }
        )

    view = public_board_view(
        board,
        max_board_age_hours=settings.hosted_picks_max_observation_age_hours,
    )
    return _json_response({"production_fetch": "/fetch/nfl", **view})


@app.route(route="fetch/nfl", methods=["POST"])
def fetch_nfl(req: func.HttpRequest) -> func.HttpResponse:
    """DEPRECATED: Legacy manual trigger. Use /api/pipeline/trigger instead.

    This route triggers the old board path (run_prediction_board) which writes
    to predictions/latest.json, NOT the pipeline/<date>/ path the timer uses.
    Kept for backwards compatibility but should be migrated.
    """
    if (req.method or "").upper() != "POST":
        # A GET must never start a paid capture / board rewrite (POST-only since 2026-10-21).
        return func.HttpResponse(
            body=json.dumps({"error": "method not allowed; /fetch/nfl is POST-only"}),
            status_code=405,
            mimetype="application/json",
            headers={"Allow": "POST"},
        )
    logger.warning("DEPRECATED_ROUTE_CALLED: route=/fetch/nfl, use /api/pipeline/trigger instead")
    return _fetch_nfl_response(req)


@app.route(
    route="api/nfl/fetch",
    methods=["GET", "POST"],
    auth_level=func.AuthLevel.ANONYMOUS,
)
def api_nfl_fetch(req: func.HttpRequest) -> func.HttpResponse:
    """Dashboard-safe GET/POST read of stored picks; never captures paid provider data."""
    return _picks_response(req, dashboard_safe=True)


def _log_live_picks(card: dict[str, Any]) -> None:
    """``LIVE_PICKS:`` line plus queryable dimensions (``live_pick_count``, ``live_picks``)
    for a card that is being served."""
    entries = live_pick_entries(card)
    logger.info(
        "%s",
        live_pick_summary(card),
        extra={
            "custom_dimensions": {
                "event": "live_picks",
                "live_pick_count": len(entries),
                "live_picks": json.dumps(entries, separators=(",", ":")),
            }
        },
    )


def _fetch_nfl_response(req: func.HttpRequest) -> func.HttpResponse:
    """Refresh the board and return capture plus pick-card payload."""
    settings = Settings()
    staking_policy = _staking_policy(settings)
    if not _is_configured(settings.the_odds_api_key):
        return _json_response(
            {
                "ready": False,
                "staking_policy": staking_policy,
                "production_fetch": "/fetch/nfl",
                "blockers": ["THE_ODDS_API_KEY is not configured"],
            },
            status_code=503,
        )

    try:
        season = _season_from_request(req)
        capture_limit = _int_param(req, "capture_limit", settings.hosted_capture_limit)
        lookahead_hours = _int_param(req, "lookahead_hours", DEFAULT_LOOKAHEAD_HOURS)
    except ValueError as error:
        return _json_response({"error": safe_error_text(error)}, status_code=400)

    hydration_error = _hydrate_cloud_data(settings)
    if hydration_error is not None:
        return _json_response(
            {
                "ready": False,
                "board_refresh_ready": False,
                "staking_policy": staking_policy,
                "production_fetch": "/fetch/nfl",
                "blockers": [hydration_error],
            },
            status_code=503,
        )

    try:
        result = run_prediction_board(
            settings,
            season,
            capture_limit=capture_limit,
            unlock_staking=settings.gbsv_nfl_unlock_staking,
        )
        persisted_blob_count = persist_data_dir(settings.gbsv_nfl_data_dir)
    except Exception as error:
        logger.exception(
            "Paid NFL fetch failed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        return _json_response(
            {
                "ready": False,
                "staking_policy": staking_policy,
                "production_fetch": "/fetch/nfl",
                "blockers": [
                    f"paid NFL fetch failed: {type(error).__name__}: "
                    f"{safe_error_text(error, limit=200)}"
                ],
            },
            status_code=503,
        )

    # One read of the board this fetch just published: readiness certifies it and the
    # card is built from it, so a concurrent refresh cannot split the two.
    board_snapshot = load_board_snapshot(settings.gbsv_nfl_data_dir)
    try:
        readiness = evaluate_readiness(
            settings.gbsv_nfl_data_dir,
            thresholds=_hosted_readiness_thresholds(settings),
            board=board_snapshot,
        )
    except (RuntimeError, ValueError) as error:
        # Fail closed when SQL store unavailable or observation timestamps invalid
        logger.warning(
            "Readiness evaluation failed, failing closed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        return _json_response(
            {
                "ready": False,
                "serving_status": "UNAVAILABLE",
                "staking_policy": staking_policy,
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": [
                    f"readiness check failed: {type(error).__name__}: "
                    f"{safe_error_text(error, limit=200)}"
                ],
            },
            status_code=200,  # Dashboard-safe: degraded but not 503
        )
    pick_card: dict[str, Any]
    try:
        pick_card = {
            "ready": readiness.ready,
            "serving_status": "READY" if readiness.ready else "DEGRADED_RESEARCH_ONLY",
            "blockers": list(readiness.blockers),
            **build_today_pick_card(
                settings.gbsv_nfl_data_dir,
                season=season,
                lookahead_hours=lookahead_hours,
                unlock_staking=settings.gbsv_nfl_unlock_staking,
                board=board_snapshot,
            ).payload,
        }
        mismatch = (
            board_snapshot_mismatch(readiness.evidence, pick_card) if readiness.ready else None
        )
        if mismatch is not None:
            logger.warning("%s", mismatch)
            pick_card.update(
                ready=False,
                serving_status="DEGRADED_RESEARCH_ONLY",
                blockers=[*(pick_card.get("blockers") or []), mismatch],
                official_bet_count=0,
                official_bets=[],
            )
        if pick_card.get("ready"):
            _log_live_picks(pick_card)
    except Exception as error:
        logger.exception(
            "Fetch succeeded but pick-card generation failed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        pick_card = {
            "ready": False,
            "serving_status": "UNAVAILABLE",
            "staking_policy": staking_policy,
            "official_bet_count": 0,
            "official_bets": [],
            "tracking_lean_count": 0,
            "tracking_leans": [],
            "pick_count": 0,
            "picks": [],
            "blockers": [
                f"pick-card generation failed: {type(error).__name__}: "
                f"{safe_error_text(error, limit=200)}"
            ],
        }

    pick_card_ready = bool(pick_card.get("ready"))
    official_bets = (
        pick_card.get("official_bets") if isinstance(pick_card.get("official_bets"), list) else []
    )
    tracking_leans = (
        pick_card.get("tracking_leans") if isinstance(pick_card.get("tracking_leans"), list) else []
    )
    picks = pick_card.get("picks") if isinstance(pick_card.get("picks"), list) else []

    response_payload = {
        "schema_version": "nfl-fetch-v2",
        "ready": pick_card_ready,
        "serving_status": "READY" if pick_card_ready else "DEGRADED_RESEARCH_ONLY",
        "research_card_available": pick_card.get("serving_status") != "UNAVAILABLE",
        "board_refresh_ready": True,
        "readiness": {
            "ready": readiness.ready,
            "generated_at_utc": readiness.generated_at_utc,
            "blockers": list(readiness.blockers),
            "evidence": readiness.evidence,
        },
        "staking_policy": staking_policy,
        "production_fetch": "/fetch/nfl",
        "capture_limit": capture_limit,
        "lookahead_hours": lookahead_hours,
        "persisted_blob_count": persisted_blob_count,
        "pick_card_ready": pick_card_ready,
        "official_bet_count": int(pick_card.get("official_bet_count") or 0),
        "official_bets": official_bets,
        "tracking_lean_count": int(pick_card.get("tracking_lean_count") or 0),
        "tracking_leans": tracking_leans,
        "pick_count": int(pick_card.get("pick_count") or 0),
        "picks": picks,
        "pick_card": pick_card,
        **asdict(result),
    }
    return _json_response(response_payload)


@app.route(route="predict", methods=["GET"])
def predict(req: func.HttpRequest) -> func.HttpResponse:
    """Return fail-closed 15-cell states for a requested game based on readiness gates."""
    settings = Settings()
    game_id = (req.params.get("game_id") or "").strip()
    if not game_id:
        return _json_response({"error": "game_id query parameter is required"}, status_code=400)

    hydration_error = _hydrate_cloud_data(settings)
    if hydration_error is not None:
        states = complete_market_states(
            game_id=game_id,
            observed={},
            unavailable_reason="cloud data hydration failed",
            provenance=(hydration_error,),
        )
        return _json_response(
            {
                "game_id": game_id,
                "ready": False,
                "blockers": [hydration_error],
                "market_states": [_serialize_market_state(state) for state in states],
            },
            status_code=503,
        )
    try:
        readiness = evaluate_readiness(settings.gbsv_nfl_data_dir)
    except (RuntimeError, ValueError) as error:
        # Fail closed when SQL store unavailable or observation timestamps invalid
        logger.warning(
            "Readiness evaluation failed, failing closed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        blocker_msg = (
            f"readiness check failed: {type(error).__name__}: {safe_error_text(error, limit=200)}"
        )
        states = complete_market_states(
            game_id=game_id,
            observed={},
            unavailable_reason="readiness check failed",
            provenance=(blocker_msg,),
        )
        return _json_response(
            {
                "game_id": game_id,
                "ready": False,
                "blockers": [blocker_msg],
                "market_states": [_serialize_market_state(state) for state in states],
            },
            status_code=503,
        )
    if not readiness.ready:
        states = complete_market_states(
            game_id=game_id,
            observed={},
            unavailable_reason="readiness gates failed",
            provenance=readiness.blockers,
        )
        return _json_response(
            {
                "game_id": game_id,
                "ready": False,
                "readiness": {
                    "generated_at_utc": readiness.generated_at_utc,
                    "quote_date_utc": readiness.quote_date_utc,
                    "blockers": list(readiness.blockers),
                    "evidence": readiness.evidence,
                },
                "market_states": [_serialize_market_state(state) for state in states],
            },
            status_code=503,
        )

    serving_window = readiness.evidence.get("serving_window")
    if not isinstance(serving_window, dict):
        return _json_response(
            {"game_id": game_id, "ready": False, "blockers": ["serving window missing"]},
            status_code=503,
        )
    start_raw = serving_window.get("start_utc")
    end_raw = serving_window.get("end_utc")
    if not isinstance(start_raw, str) or not isinstance(end_raw, str):
        return _json_response(
            {"game_id": game_id, "ready": False, "blockers": ["serving window invalid"]},
            status_code=503,
        )
    store = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings)
    observations = store.between_utc(
        datetime.fromisoformat(start_raw),
        datetime.fromisoformat(end_raw),
    )
    observed_by_cell: dict[tuple[Any, Any], MarketState] = {}
    for observation in observations:
        if observation.game_id != game_id:
            continue
        key = (observation.segment, observation.market)
        current = observed_by_cell.get(key)
        if current is None or (
            observation.provider_timestamp_utc > _parse_market_state_timestamp(current)
        ):
            observed_by_cell[key] = MarketState(
                game_id=game_id,
                segment=observation.segment,
                market=observation.market,
                availability=AvailabilityStatus.AVAILABLE,
                decision=DecisionStatus.PASS,
                provider=observation.provider,
                bookmaker=observation.bookmaker,
                reason="quote observed; decision model not enabled for betting actions",
                provenance=(
                    f"provider_timestamp_utc={observation.provider_timestamp_utc.isoformat()}",
                    f"raw_payload_ref={observation.raw_payload_ref}",
                ),
            )

    states = complete_market_states(
        game_id=game_id,
        observed=observed_by_cell,
        unavailable_reason="no direct quote observed for this cell in serving window",
        provenance=(f"serving_window={start_raw}/{end_raw}",),
    )
    return _json_response(
        {
            "game_id": game_id,
            "ready": True,
            "readiness": {
                "generated_at_utc": readiness.generated_at_utc,
                "quote_date_utc": readiness.quote_date_utc,
                "blockers": [],
                "evidence": readiness.evidence,
            },
            "market_states": [_serialize_market_state(state) for state in states],
        }
    )


@app.route(route="picks/today", methods=["GET"])
def picks_today(req: func.HttpRequest) -> func.HttpResponse:
    """Return today's research pick card; official staking remains PASS."""
    return _picks_response(req, dashboard_safe=False)


@app.route(route="api/nfl/picks", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def nfl_picks(req: func.HttpRequest) -> func.HttpResponse:
    """Dashboard-safe picks alias that always returns a machine-readable payload."""
    return _picks_response(req, dashboard_safe=True)


@app.route(route="api/nfl/diagnostics", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def nfl_model_diagnostics(req: func.HttpRequest) -> func.HttpResponse:
    """Return the published read-only model audit; this route never captures odds."""
    card_response = _picks_response(req, dashboard_safe=True)
    try:
        card = json.loads(card_response.get_body())
    except (TypeError, json.JSONDecodeError):
        logger.exception("Published NFL diagnostics response was not valid JSON")
        return _json_response(
            {
                "schema_version": "nfl-diagnostics-response-v1",
                "ready": False,
                "staking_policy": "PASS",
                "error": "published research card response was invalid",
            },
            status_code=502,
        )
    if not isinstance(card, dict):
        return _json_response(
            {
                "schema_version": "nfl-diagnostics-response-v1",
                "ready": False,
                "staking_policy": "PASS",
                "error": "published research card response was not an object",
            },
            status_code=502,
        )

    diagnostics = card.get("model_diagnostics")
    selected_games: list[dict[str, Any]] | None = None
    game_id = (req.params.get("game_id") or "").strip()
    if game_id:
        games = diagnostics.get("games") if isinstance(diagnostics, dict) else None
        if not isinstance(games, list):
            return _json_response(
                {
                    "schema_version": "nfl-diagnostics-response-v1",
                    "ready": bool(card.get("ready")),
                    "staking_policy": card.get("staking_policy", "PASS"),
                    "game_id": game_id,
                    "error": "published diagnostics are unavailable for this game",
                },
                status_code=404,
            )
        selected_games = [
            game for game in games if isinstance(game, dict) and game.get("game_id") == game_id
        ]
        if not selected_games:
            return _json_response(
                {
                    "schema_version": "nfl-diagnostics-response-v1",
                    "ready": bool(card.get("ready")),
                    "staking_policy": card.get("staking_policy", "PASS"),
                    "game_id": game_id,
                    "error": "game_id is not in the published diagnostics window",
                },
                status_code=404,
            )

    diagnostics_payload = diagnostics if isinstance(diagnostics, dict) else None
    if diagnostics_payload is not None and selected_games is not None:
        diagnostics_payload = {**diagnostics_payload, "games": selected_games}
    return _json_response(
        {
            "schema_version": "nfl-diagnostics-response-v1",
            "ready": bool(card.get("ready")),
            "ready_semantics": card.get("ready_semantics"),
            "serving_status": card.get("serving_status"),
            "staking_policy": card.get("staking_policy", "PASS"),
            "generated_at_utc": card.get("generated_at_utc"),
            "model_version": card.get("model_version"),
            "run_id": card.get("run_id"),
            "diagnostics_available": diagnostics_payload is not None,
            "model_diagnostics": diagnostics_payload,
            "warnings": card.get("warnings", []),
            "staking_blockers": card.get("staking_blockers", []),
            "blockers": card.get("blockers", []),
        },
        status_code=card_response.status_code,
    )


@app.route(route="api/tracking/summary", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def tracking_summary(req: func.HttpRequest) -> func.HttpResponse:
    """Return paper-trading CLV and ROI summary statistics."""
    from gbsv_nfl.domain.markets import Market, Segment
    from gbsv_nfl.tracking.ledger import BetRecordStore, compute_clv_summary

    settings = Settings()
    season_param = req.params.get("season")
    segment_param = req.params.get("segment")
    market_param = req.params.get("market")

    try:
        store = BetRecordStore(settings.gbsv_nfl_data_dir)

        if segment_param and market_param:
            try:
                segment = Segment(segment_param)
                market = Market(market_param)
            except ValueError as error:
                return _json_response(
                    {"error": f"Invalid segment or market: {error}"}, status_code=400
                )
            records = store.for_segment_market(segment, market)
            scope = f"{segment.value}_{market.value}"
        elif season_param:
            try:
                season = int(season_param)
            except ValueError:
                return _json_response({"error": "Invalid season parameter"}, status_code=400)
            records = store.for_season(season)
            scope = f"season_{season}"
        else:
            records = store.all()
            scope = "all_time"

        summary = compute_clv_summary(records)

        return _json_response(
            {
                "schema_version": "nfl-tracking-summary-v1",
                "scope": scope,
                "total_bets": summary.total_bets,
                "bets_with_closing": summary.bets_with_closing,
                "bets_graded": summary.bets_graded,
                "mean_clv_points": summary.mean_clv_points,
                "mean_clv_probability": summary.mean_clv_probability,
                "beat_close_count": summary.beat_close_count,
                "beat_close_rate": summary.beat_close_rate,
                "won_count": summary.won_count,
                "lost_count": summary.lost_count,
                "push_count": summary.push_count,
                "void_count": summary.void_count,
                "win_rate": summary.win_rate,
                "roi": summary.roi,
                "total_staked": summary.total_staked,
                "total_profit": summary.total_profit,
            }
        )
    except Exception as error:
        logger.exception("Tracking summary failed: %s", error)
        return _json_response(
            {"error": f"Tracking summary failed: {type(error).__name__}"},
            status_code=500,
        )


# Dashboard reads (api/nfl/fetch) are polled concurrently. Each uncached call
# re-downloads every blob (incl. the ~550 MB odds SQLite) and loads the quote
# window, so parallel polls exhausted the 2 GB Flex worker (exit 137) and ran
# 100-300 s. Serve them single-flight with a short per-worker cache.
_PICKS_CACHE_TTL_SECONDS = 120.0
_HYDRATE_TTL_SECONDS = 300.0
_picks_lock = threading.Lock()
_picks_cache: dict[tuple[str, str], tuple[float, int, bytes, str]] = {}
_hydrate_lock = threading.Lock()
_last_hydrate_monotonic: float | None = None


READY_PATH_STAKING_BLOCKER = (
    "staking policy is PASS: CLV promotion and sizing, exposure and kill-switch "
    "evidence are not in place"
)


def _picks_response(req: func.HttpRequest, *, dashboard_safe: bool) -> func.HttpResponse:
    if not dashboard_safe:
        return _served_picks_response(_picks_response_uncached(req, dashboard_safe=False))
    key = _picks_snapshot_key(req)
    if key in _PICKS_SNAPSHOT_KEYS:
        # Read-time freshness expires old recommendations without model computation.
        snapshot = _load_picks_snapshot(key, allow_stale=True)
        if snapshot is not None:
            return func.HttpResponse(body=snapshot, status_code=200, mimetype="application/json")
    with _picks_lock:
        cached = _picks_cache.get(key)
        if cached is not None and time.monotonic() - cached[0] < _PICKS_CACHE_TTL_SECONDS:
            _, status, body, mimetype = cached
            return _served_picks_response(
                func.HttpResponse(body=body, status_code=status, mimetype=mimetype)
            )
        response = _picks_response_uncached(req, dashboard_safe=True)
        if response.status_code == 200:
            _picks_cache[key] = (
                time.monotonic(),
                response.status_code,
                response.get_body(),
                response.mimetype or "application/json",
            )
        return _served_picks_response(response)


def _served_picks_response(response: func.HttpResponse) -> func.HttpResponse:
    """Expire recommendations at the final response boundary, including cold builds."""
    if response.status_code != 200:
        return response
    served = serve_pick_card(
        json.loads(response.get_body()),
        datetime.now(UTC),
        max_snapshot_age_seconds=_PICKS_SNAPSHOT_MAX_AGE_SECONDS,
    )
    return func.HttpResponse(
        body=json.dumps(redact_any(served)),
        status_code=response.status_code,
        mimetype=response.mimetype or "application/json",
    )


def _hydrate_cloud_data_cached(settings: Settings) -> str | None:
    """Cached hydration for dashboard pick cards."""
    global _last_hydrate_monotonic
    with _hydrate_lock:
        now = time.monotonic()
        if (
            _last_hydrate_monotonic is not None
            and now - _last_hydrate_monotonic < _HYDRATE_TTL_SECONDS
        ):
            return None
        error = _hydrate_cloud_data(settings, profile="picks")
        if error is None:
            _last_hydrate_monotonic = now
        return error


def _picks_response_uncached(
    req: func.HttpRequest,
    *,
    dashboard_safe: bool,
    ledger_records: tuple[Any, ...] | None = None,
    season: int | None = None,
    readiness: ReadinessReport | None = None,
    observation_store: Any | None = None,
    now_utc: datetime | None = None,
    board: BoardSnapshot | None = None,
) -> func.HttpResponse:
    """Readiness-gated pick card for one request or one snapshot horizon.

    The board is read once (or ``board`` is the snapshot the caller's ``readiness`` was
    evaluated on) and the same snapshot feeds readiness and the card. A READY response
    additionally requires the card's board identity to equal the one readiness
    certified; otherwise the response fails closed (``BOARD_SNAPSHOT_MISMATCH``).
    """
    settings = Settings()
    staking_policy = _staking_policy(settings)
    try:
        if season is None:
            season = _season_from_request(req)
        lookahead_hours = _int_param(req, "lookahead_hours", DEFAULT_LOOKAHEAD_HOURS)
    except ValueError as error:
        return _json_response({"error": safe_error_text(error)}, status_code=400)
    
    hydration_error = (
        _hydrate_cloud_data_cached(settings)
        if dashboard_safe
        else _hydrate_cloud_data(settings, profile="picks")
    )
    if hydration_error is not None:
        status_code = 200 if dashboard_safe else 503
        return _json_response(
            {
                "ready": False,
                "staking_policy": staking_policy,
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": [hydration_error],
            },
            status_code=status_code,
        )
    if board is None:
        board = load_board_snapshot(settings.gbsv_nfl_data_dir)
    try:
        if readiness is None:
            readiness_start = time.monotonic()
            readiness = evaluate_readiness(
                settings.gbsv_nfl_data_dir,
                thresholds=_hosted_readiness_thresholds(settings),
                board=board,
            )
            if dashboard_safe:  # Snapshot path only
                logger.info("Readiness check elapsed: %.1fs", time.monotonic() - readiness_start)
        elif dashboard_safe:
            logger.info("Readiness check elapsed: 0.0s (shared across snapshot horizons)")
    except (RuntimeError, ValueError) as error:
        # Fail closed when SQL store unavailable or observation timestamps invalid
        logger.warning(
            "Readiness evaluation failed, failing closed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        status_code = 200 if dashboard_safe else 503
        return _json_response(
            {
                "ready": False,
                "serving_status": "UNAVAILABLE",
                "staking_policy": staking_policy,
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": [
                    f"readiness check failed: {type(error).__name__}: "
                    f"{safe_error_text(error, limit=200)}"
                ],
            },
            status_code=status_code,
        )
    if not readiness.ready:
        if dashboard_safe:
            try:
                card_start = time.monotonic()
                card = build_today_pick_card(
                    settings.gbsv_nfl_data_dir,
                    season=season,
                    lookahead_hours=lookahead_hours,
                    unlock_staking=False,
                    ledger_records=ledger_records,
                    observation_store=observation_store,
                    now_utc=now_utc,
                    board=board,
                ).payload
                logger.info("Card build (degraded) elapsed: %.1fs", time.monotonic() - card_start)
            except Exception as error:
                logger.exception(
                    "Degraded dashboard pick-card generation failed: %s: %s",
                    type(error).__name__,
                    safe_error_text(error),
                )
                return _json_response(
                    {
                        "ready": False,
                        "serving_status": "UNAVAILABLE",
                        "staking_policy": staking_policy,
                        "official_bet_count": 0,
                        "pick_count": 0,
                        "picks": [],
                        "blockers": [
                            *readiness.blockers,
                            (
                                f"pick-card generation failed: "
                                f"{type(error).__name__}: {safe_error_text(error, limit=200)}"
                            ),
                        ],
                    }
                )
            # Dashboard contract: ``ready`` means "card is published and readable";
            # ``blockers`` would hide every row client-side. Staking readiness is
            # reported separately and official_bets stay empty under PASS policy.
            return _json_response(
                {
                    "ready": True,
                    "ready_semantics": "card_published",
                    "staking_ready": False,
                    "serving_status": "DEGRADED_RESEARCH_ONLY",
                    "staking_blockers": list(readiness.blockers),
                    "warnings": list(readiness.blockers),
                    **card,
                    "official_bet_count": 0,
                    "official_bets": [],
                }
            )
        status_code = 200 if dashboard_safe else 503
        return _json_response(
            {
                "ready": False,
                "staking_policy": staking_policy,
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": list(readiness.blockers),
            },
            status_code=status_code,
        )
    try:
        card_start = time.monotonic()
        card = build_today_pick_card(
            settings.gbsv_nfl_data_dir,
            season=season,
            lookahead_hours=lookahead_hours,
            unlock_staking=settings.gbsv_nfl_unlock_staking,
            ledger_records=ledger_records,
            observation_store=observation_store,
            now_utc=now_utc,
            board=board,
        ).payload
        if dashboard_safe:
            logger.info("Card build (ready) elapsed: %.1fs", time.monotonic() - card_start)
    except Exception as error:
        logger.exception(
            "Pick-card generation failed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        status_code = 200 if dashboard_safe else 503
        return _json_response(
            {
                "ready": False,
                "staking_policy": staking_policy,
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": [
                    f"pick-card generation failed: {type(error).__name__}: "
                    f"{safe_error_text(error, limit=200)}"
                ],
            },
            status_code=status_code,
        )
    # Defensive: never claim READY for a card built from a different board than the one
    # readiness certified (e.g. a caller-supplied readiness without its board snapshot).
    mismatch = board_snapshot_mismatch(readiness.evidence, card)
    if mismatch is not None:
        logger.warning("%s", mismatch)
        if dashboard_safe:
            return _json_response(
                {
                    "ready": True,
                    "ready_semantics": "card_published",
                    "staking_ready": False,
                    "serving_status": "DEGRADED_RESEARCH_ONLY",
                    "staking_blockers": [mismatch],
                    "warnings": [mismatch],
                    **card,
                    "official_bet_count": 0,
                    "official_bets": [],
                }
            )
        return _json_response(
            {
                "ready": False,
                "staking_policy": staking_policy,
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": [mismatch],
            },
            status_code=503,
        )
    # Logged only once the card is the one that will be served (board identity verified),
    # for every request mode.
    _log_live_picks(card)
    # Readiness passed (unvalidated optional targets excluded). Staking is still PASS:
    # no CLV promotion and no sizing/exposure/kill-switch policy, so staking stays not
    # ready and official_bets stay empty. Same dashboard fields as the degraded path.
    return _json_response(
        {
            "ready": True,
            "ready_semantics": "card_published",
            "serving_status": "READY",
            "staking_ready": False,
            "staking_blockers": [READY_PATH_STAKING_BLOCKER],
            "warnings": [],
            **card,
        }
    )


@app.route(route="data/upload", methods=["POST"])
def upload_data_artifact(req: func.HttpRequest) -> func.HttpResponse:
    """Upload allowlisted readiness artifacts using the Function managed identity."""
    settings = Settings()
    if not settings.gbsv_nfl_enable_data_upload:
        return _json_response({"error": "data upload is disabled"}, status_code=403)

    blob_name = (req.params.get("blob_name") or "").strip()
    if not _DATA_UPLOAD_BLOB_PATTERN.fullmatch(blob_name):
        return _json_response({"error": "blob_name is not allowlisted"}, status_code=400)

    payload = req.get_body()
    if not payload:
        return _json_response({"error": "request body is required"}, status_code=400)

    container = open_container()
    if container is None:
        return _json_response({"error": "Blob persistence is not configured"}, status_code=503)
    container.upload_blob(blob_name, payload)
    return _json_response({"uploaded": blob_name, "bytes": len(payload)})


def _serialize_market_state(state: MarketState) -> dict[str, Any]:
    return {
        "game_id": state.game_id,
        "segment": state.segment.value,
        "market": state.market.value,
        "availability": state.availability.value,
        "decision": state.decision.value,
        "provider": state.provider,
        "bookmaker": state.bookmaker,
        "reason": state.reason,
        "provenance": list(state.provenance),
    }


def _hosted_readiness_thresholds(settings: Settings) -> ReadinessThresholds:
    return ReadinessThresholds(
        min_games_covered_today=settings.hosted_picks_min_games_covered,
        min_full_15_groups_today=settings.hosted_picks_min_full_15_groups,
        max_observation_age_hours=settings.hosted_picks_max_observation_age_hours,
        max_prediction_age_hours=settings.hosted_picks_max_prediction_age_hours,
        min_rows_per_required_target=settings.hosted_picks_min_rows_per_required_target,
        min_distinct_games_per_required_target=(
            settings.hosted_picks_min_distinct_games_per_required_target
        ),
        required_fg_targets=parse_required_targets_csv(
            settings.hosted_picks_required_fg_targets,
            default=DEFAULT_REQUIRED_FG_TARGETS,
        ),
        required_1h_targets=parse_required_targets_csv(
            settings.hosted_picks_required_1h_targets,
            default=DEFAULT_REQUIRED_1H_TARGETS,
        ),
        required_1q_targets=parse_required_targets_csv(
            settings.hosted_picks_required_1q_targets,
            default=DEFAULT_REQUIRED_1Q_TARGETS,
        ),
    )


def _hydrate_cloud_data(settings: Settings, *, profile: str = "full") -> str | None:
    try:
        hydrated = hydrate_data_dir(settings.gbsv_nfl_data_dir, profile=profile)
    except Exception as error:
        logger.exception(
            "Cloud data hydration failed: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        return (
            f"cloud data hydration failed: {type(error).__name__}: "
            f"{safe_error_text(error, limit=200)}"
        )
    if blob_persistence_configured() and hydrated == 0:
        return "cloud data hydration returned no artifacts"
    if hydrated:
        logger.info("Hydrated %d blob-backed data files", hydrated)
    return None


def _season_from_request(req: func.HttpRequest) -> int:
    raw = req.params.get("season")
    if raw:
        season = int(raw)
        if season < 1920:
            raise ValueError("season must be 1920 or later")
        return season
    now = datetime.now(UTC)
    return now.year if now.month >= 8 else now.year - 1


def _int_param(req: func.HttpRequest, name: str, default: int) -> int:
    raw = req.params.get(name)
    if not raw:
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must be greater than or equal to zero")
    return value


def _parse_market_state_timestamp(state: MarketState) -> datetime:
    for value in state.provenance:
        if value.startswith("provider_timestamp_utc="):
            raw = value.split("=", maxsplit=1)[1]
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return datetime.fromtimestamp(0, UTC)


@app.route(route="api/admin/sql-migrate", methods=["POST"])
def admin_sql_migrate(req: func.HttpRequest) -> func.HttpResponse:
    """Function-key-protected, memory-bounded SQLite -> Azure SQL migration/parity.

    Query parameters:
        action: 'migrate' (default), 'parity', 'typed_backfill'
            (time-bounded keyset UPDATE batches; resume with next_after), or
            'readiness_index' (resumable quote_ts index build in <=3-min slices;
            repeat until index_ready; run by the release pipeline)
        dry_run: 'true' to only report counts (migrate)
        after/limit: keyset chunk by observation_id (resume with next_after)
        include_dropped: 'true' to also migrate dropped quotes (migrate)
        refresh: 'true' to re-download the SQLite snapshot (parity always refreshes)
        sample_size: parity sample count
    Idempotent: only rows whose primary key is absent are inserted.
    """
    from gbsv_nfl.storage.sql_migration import check_parity_streaming, migrate_chunk
    from gbsv_nfl.storage.sql_observations import SqlObservationStore

    settings = Settings()
    if not settings.sql_server_name or not settings.sql_database_name:
        return _json_response({"error": "sql_not_configured"}, 400)
    action = req.params.get("action", "migrate").lower()

    def flag(name: str) -> bool:
        return str(req.params.get(name, "false")).lower() == "true"

    try:
        limit = max(1, min(20000, int(req.params.get("limit", "5000"))))
        sample_size = max(1, min(2000, int(req.params.get("sample_size", "200"))))
    except ValueError:
        return _json_response({"error": "invalid_numeric_param"}, 400)
    client_id = (
        os.environ.get("AZURE_CLIENT_ID", "").strip()
        or os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112
    )
    sql_store = SqlObservationStore(
        server=settings.sql_server_name,
        database=settings.sql_database_name,
        client_id=client_id or None,
    )
    try:
        if action == "parity":
            parity = check_parity_streaming(sql_store, sample_size=sample_size)
            return _json_response(parity)
        if action == "readiness_index":
            minutes = max(1, min(3, int(req.params.get("max_minutes", "3"))))
            return _json_response(sql_store.readiness_index_step(max_minutes=minutes))
        if action == "typed_backfill":
            budget = max(10.0, min(180.0, float(req.params.get("max_seconds", "150"))))
            return _json_response(
                sql_store.typed_backfill_step(
                    after=req.params.get("after", ""), batch=limit, max_seconds=budget
                )
            )
        if not flag("dry_run") and not flag("allow_after_retention"):
            # Re-migrating the frozen SQLite snapshot would re-insert rows the odds
            # retention archived and deleted (docs/runbooks/ODDS_RETENTION.md).
            # Fails closed: an unreadable retention state also refuses.
            from gbsv_nfl.storage.blob_sync import open_container
            from gbsv_nfl.storage.odds_retention import migration_blocked_reason

            try:
                container = open_container()
            except Exception:
                container = None
            blocked = migration_blocked_reason(container)
            if blocked:
                return _json_response({"error": blocked}, 409)
        return _json_response(
            migrate_chunk(
                sql_store,
                after=req.params.get("after", ""),
                limit=limit,
                include_dropped=flag("include_dropped"),
                dry_run=flag("dry_run"),
                refresh=flag("refresh"),
            )
        )
    except Exception as error:
        logger.error("admin_sql_migrate failed: %s", error, exc_info=True)
        return _json_response({"error": type(error).__name__}, 500)
    finally:
        sql_store.close()


@app.route(route="api/admin/odds-export", methods=["POST"])
def admin_odds_export(req: func.HttpRequest) -> func.HttpResponse:
    """Function-key-protected, READ-ONLY dump of SQL odds observations to blob.

    Query parameters: season (default 2026). Exports spread/total quotes for every
    book and timestamp to ``exports/odds_observations/<season>_spread_total_<UTC>.csv.gz``
    in the data container. SELECT-only; never writes SQL.
    """
    import tempfile

    from gbsv_nfl.storage.odds_export import export_blob_name, export_season_with_retry
    from gbsv_nfl.storage.sql_observations import SqlObservationStore

    settings = Settings()
    if not settings.sql_server_name or not settings.sql_database_name:
        return _json_response({"error": "sql_not_configured"}, 400)
    try:
        season = int(req.params.get("season", "2026"))
    except ValueError:
        return _json_response({"error": "invalid_season"}, 400)
    if not 2020 <= season <= 2100:
        return _json_response({"error": "invalid_season"}, 400)
    client_id = (
        os.environ.get("AZURE_CLIENT_ID", "").strip()
        or os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112
    )
    sql_store = SqlObservationStore(
        server=settings.sql_server_name,
        database=settings.sql_database_name,
        client_id=client_id or None,
    )
    blob_name = export_blob_name(season, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    try:
        logger.info(f"Starting odds export for season {season} to {blob_name}")
        with tempfile.TemporaryFile() as fh:
            logger.info("Exporting to temporary file with retry logic...")
            def _fresh_connection() -> Any:
                # Drop the store's cached connection so each retry opens a new one;
                # export_season_with_retry closes every connection it is handed.
                sql_store._connection = None
                return sql_store._get_connection()

            rows = export_season_with_retry(_fresh_connection, fh, season=season)
            size = fh.tell()
            logger.info(f"Exported {rows} rows ({size} bytes), uploading to blob...")
            fh.seek(0)
            _upload_export_blob(settings, blob_name, fh)
        logger.info(f"Upload complete: {blob_name}")
        return _json_response({"blob": blob_name, "rows": rows, "bytes": size})
    except Exception as error:
        logger.error("admin_odds_export failed: %s", error, exc_info=True)
        return _json_response({"error": type(error).__name__, "message": str(error)}, 500)
    finally:
        sql_store.close()


def _upload_export_blob(settings: Settings, blob_name: str, data: Any) -> None:
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient

    account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112
    client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112
    credential = (
        DefaultAzureCredential(managed_identity_client_id=client_id)
        if client_id
        else DefaultAzureCredential()
    )
    service = BlobServiceClient(
        account_url=f"https://{account}.blob.core.windows.net", credential=credential
    )
    container = settings.gbsv_nfl_blob_container or "gbsv-nfl-data"
    service.get_blob_client(container, blob_name).upload_blob(data, overwrite=True)


_PICKS_SNAPSHOT_BLOB = "predictions/picks_snapshot.json"
_PICKS_SNAPSHOT_MAX_AGE_SECONDS = 45 * 60
_PICKS_SNAPSHOT_LOCAL_TTL_SECONDS = 60.0
# Stale snapshots are still served (never a live compute) up to this age: live
# pick-card computes on many cold Flex instances piled up on Azure SQL and storage
# (2026-10-14 incident), so dashboard reads must stay O(blob read).
_PICKS_SNAPSHOT_STALE_MAX_AGE_SECONDS = 24 * 3600
# (season, lookahead_hours) query keys the dashboard polls; each gets a snapshot.
_PICKS_SNAPSHOT_KEYS: tuple[tuple[str, str], ...] = (("", ""), ("", "168"), ("", "240"))
_snapshot_lock = threading.Lock()
_snapshot_cache: dict[tuple[str, str], tuple[float, bytes | None, bool]] = {}


def _picks_snapshot_key(req: func.HttpRequest) -> tuple[str, str]:
    """Canonical snapshot key: the current season and default lookahead collapse to "".

    The dashboard polls ``?season=<current>&lookahead_hours=<n>``; without this the
    explicit params missed the snapshot and each call hydrated and computed live.
    """
    from gbsv_nfl.evaluation.picks import DEFAULT_LOOKAHEAD_HOURS
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season

    season = (req.params.get("season") or "").strip()
    lookahead = (req.params.get("lookahead_hours") or "").strip()
    try:
        if season and int(season) == get_current_nfl_season():
            season = ""
    except ValueError:
        pass
    try:
        if lookahead and int(lookahead) == DEFAULT_LOOKAHEAD_HOURS:
            lookahead = ""
        elif lookahead:
            lookahead = str(int(lookahead))
    except ValueError:
        pass
    return season, lookahead


def _picks_snapshot_blob(key: tuple[str, str]) -> str:
    if key == ("", ""):
        return _PICKS_SNAPSHOT_BLOB
    return f"predictions/picks_snapshot_lh{key[1]}.json"


def _load_picks_snapshot(
    key: tuple[str, str] = ("", ""), *, allow_stale: bool = False
) -> bytes | None:
    """Precomputed dashboard pick card (written by picks_snapshot_timer).

    Fresh = within ``_PICKS_SNAPSHOT_MAX_AGE_SECONDS``. With ``allow_stale`` an older
    snapshot (up to ``_PICKS_SNAPSHOT_STALE_MAX_AGE_SECONDS``) is returned too.
    """
    with _snapshot_lock:
        cached = _snapshot_cache.get(key)
        if cached is None or time.monotonic() - cached[0] >= _PICKS_SNAPSHOT_LOCAL_TTL_SECONDS:
            body: bytes | None = None
            fresh = False
            try:
                container = open_container()
                raw = container.download_blob(_picks_snapshot_blob(key)) if container else None
                if raw:
                    doc = json.loads(raw)
                    generated = datetime.fromisoformat(str(doc["snapshot_generated_at_utc"]))
                    age = (datetime.now(UTC) - generated).total_seconds()
                    if 0 <= age <= _PICKS_SNAPSHOT_STALE_MAX_AGE_SECONDS:
                        body = raw
                        fresh = age <= _PICKS_SNAPSHOT_MAX_AGE_SECONDS
            except Exception:
                logger.warning("picks snapshot unavailable", exc_info=True)
            cached = (time.monotonic(), body, fresh)
            _snapshot_cache[key] = cached
        _, body, _ = cached
        if body is None:
            return None
        # The raw cache can cross both freshness and kickoff boundaries during its
        # TTL. Re-evaluate against the current clock on every response.
        now = datetime.now(UTC)
        doc = json.loads(body)
        generated = datetime.fromisoformat(str(doc["snapshot_generated_at_utc"]))
        age = (now - generated).total_seconds()
        if not 0 <= age <= _PICKS_SNAPSHOT_STALE_MAX_AGE_SECONDS:
            return None
        if age > _PICKS_SNAPSHOT_MAX_AGE_SECONDS and not allow_stale:
            return None
        served = serve_pick_card(doc, now, max_snapshot_age_seconds=_PICKS_SNAPSHOT_MAX_AGE_SECONDS)
        return json.dumps(redact_any(served), allow_nan=False).encode("utf-8")


def build_picks_snapshot(key: tuple[str, str] = ("", "")) -> bytes | None:
    """Compute one dashboard pick card and publish it to blob.
    
    DEPRECATED for timer use: Use _build_picks_snapshot_with_context from timer
    to share hydration context across horizons. This function performs hydration
    per call (used by non-timer callers).
    """
    params = {"lookahead_hours": key[1]} if key[1] else {}
    request = func.HttpRequest(method="GET", url="/api/nfl/fetch", body=b"", params=params)
    response = _picks_response_uncached(request, dashboard_safe=True)
    if response.status_code != 200:
        return None
    doc = json.loads(response.get_body())
    doc["snapshot_generated_at_utc"] = datetime.now(UTC).isoformat()
    body = json.dumps(doc).encode("utf-8")
    container = open_container()
    if container is not None:
        container.upload_blob(_picks_snapshot_blob(key), body)
    return body


def _build_picks_snapshot_with_ledger_records(
    key: tuple[str, str],
    settings: Settings,
    season: int,
    ledger_records: tuple[Any, ...] | None,
    readiness: ReadinessReport | None = None,
    observation_store: Any | None = None,
    now_utc: datetime | None = None,
    board: BoardSnapshot | None = None,
) -> bytes | None:
    """Build snapshot with shared ledger records, preserving readiness gates (timer only).

    ``board`` is the snapshot ``readiness`` was evaluated on; every horizon gets the same.
    """
    from gbsv_nfl.evaluation.picks import DEFAULT_LOOKAHEAD_HOURS
    
    lookahead_hours = int(key[1]) if key[1] else DEFAULT_LOOKAHEAD_HOURS
    
    try:
        params = {"lookahead_hours": str(lookahead_hours)} if key[1] else {}
        request = func.HttpRequest(method="GET", url="/api/nfl/fetch", body=b"", params=params)
        
        # Use EXISTING readiness-and-response path (preserves all gates)
        # Pass ledger_records and season explicitly (no globals)
        response = _picks_response_uncached(
            request,
            dashboard_safe=True,
            ledger_records=ledger_records,
            season=season,
            readiness=readiness,
            observation_store=observation_store,
            now_utc=now_utc,
            board=board,
        )

        if response.status_code != 200:
            logger.warning(
                "Snapshot build for key=%s failed with status %d",
                key[1] or "default",
                response.status_code,
            )
            return None
        
        doc = json.loads(response.get_body())
        doc["snapshot_generated_at_utc"] = datetime.now(UTC).isoformat()
        body = json.dumps(doc).encode("utf-8")
        container = open_container()
        if container is not None:
            container.upload_blob(_picks_snapshot_blob(key), body)
        return body
    except Exception as error:
        logger.exception(
            "Snapshot build failed for key=%s: %s", key[1] or "default", safe_error_text(error)
        )
        return None


PICKS_SNAPSHOT_LOCK_SCOPE = "picks-snapshot-rebuild"
def _iso_utc(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else None


def _blob_generated_at(container: Any, name: str) -> datetime | None:
    try:
        raw = container.download_blob(name)
        return _iso_utc(json.loads(raw).get("generated_at_utc")) if raw else None
    except Exception:
        logger.warning("Snapshot freshness read failed for %s", name, exc_info=True)
        return None


def _acquire_picks_snapshot_lease(container: Any) -> tuple[str, Any]:
    """("acquired", lock) | ("held", None) | ("unavailable", None). Never breaks a lease."""
    from gbsv_nfl.concurrency.locks import DistributedLock, LockAcquisitionError, lock_blob_name

    if container is None:
        return "unavailable", None
    try:
        lock = DistributedLock(
            cast(Any, container.get_blob_client(lock_blob_name(PICKS_SNAPSHOT_LOCK_SCOPE))),
            PICKS_SNAPSHOT_LOCK_SCOPE,
            duration_seconds=60,
        )
        lock.acquire(wait=False)
        return "acquired", lock
    except LockAcquisitionError:
        return "held", None
    except Exception:
        logger.warning("Picks snapshot lease unavailable", exc_info=True)
        return "unavailable", None


def _rebuild_picks_snapshots(settings: Settings, *, trigger: str = "timer") -> dict[str, Any]:
    """Single-owner pick-card rebuild shared by the timer and post-refresh paths.

    The post-deploy refresh and the :10/:40 timer used to rebuild concurrently
    (two IO-bound readiness scans on the serverless store, slowing both). A
    renewable blob lease now admits one owner at a time; it is never broken. A
    caller that finds the lease held hands its work to the owner: the owner
    re-checks the published board when it finishes and rebuilds again from any
    board published meanwhile, so cards never trail the board until the next
    timer. Without blob persistence (local/tests) the rebuild runs unleased.
    """
    container = open_container()
    status, lock = _acquire_picks_snapshot_lease(container)
    if status == "held":
        logger.info("PICKS_SNAPSHOT_DEFERRED: trigger=%s lease held; owner rebuilds", trigger)
        return {"deferred_to_lease_owner": True, "trigger": trigger}
    try:
        built_from = (
            _blob_generated_at(container, "predictions/latest.json") if container else None
        )
        results = _rebuild_picks_snapshots_locked(settings)
        results["board_generated_at_utc"] = built_from.isoformat() if built_from else None
        latest = (
            _blob_generated_at(container, "predictions/latest.json") if container else None
        )
        if built_from is not None and latest is not None and latest > built_from:
            logger.info(
                "PICKS_SNAPSHOT_REBUILD_AGAIN: board changed during rebuild "
                "built_from=%s latest=%s",
                built_from.isoformat(),
                latest.isoformat(),
            )
            first_elapsed = results.get("elapsed_s")
            results = _rebuild_picks_snapshots_locked(settings)
            results["board_generated_at_utc"] = latest.isoformat()
            results["previous_elapsed_s"] = first_elapsed
        results["trigger"] = trigger
        results["lease"] = status
        logger.info(
            "PICKS_SNAPSHOT_REBUILD: trigger=%s lease=%s elapsed_s=%s board=%s",
            trigger,
            status,
            results.get("elapsed_s"),
            results.get("board_generated_at_utc"),
        )
        return results
    finally:
        if lock is not None:
            lock.release()


def _rebuild_picks_snapshots_locked(settings: Settings) -> dict[str, Any]:
    """Rebuild every dashboard pick-card snapshot after a board or timer refresh.

    Shares one ledger load across horizons. A failed horizon is logged and skipped
    so a single key cannot block the others.
    """
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.tracking.ledger import BetRecordStore

    started = time.monotonic()
    hydration_error = _hydrate_cloud_data(settings, profile="picks")
    if hydration_error is not None:
        logger.warning("Snapshot rebuild hydration failed: %s", hydration_error)

    season = get_current_nfl_season()
    ledger_records_for_horizons: tuple[Any, ...] | None = None
    try:
        store = BetRecordStore(settings.gbsv_nfl_data_dir)
        ledger_records_for_horizons = store.for_season(season)
        logger.info(
            "Snapshot rebuild: ledger synced, %d records for season %d, sharing across 3 horizons",
            len(ledger_records_for_horizons),
            season,
        )
    except Exception as error:
        logger.warning(
            "Snapshot rebuild: ledger sync failed: %s, horizons will sync individually",
            safe_error_text(error),
        )
        ledger_records_for_horizons = None

    # One board read per run: readiness and all three horizons use this snapshot, so a
    # board refresh mid-run cannot make readiness certify one board while a card serves
    # another (each card also re-checks its board identity before claiming READY).
    board_snapshot = load_board_snapshot(settings.gbsv_nfl_data_dir)
    # Lookahead only changes the pick card, not the serving-window SQL scan.
    # Evaluate readiness once so a cold JSON_VALUE aggregation is not paid 3x.
    shared_readiness: ReadinessReport | None = None
    try:
        readiness_start = time.monotonic()
        shared_readiness = evaluate_readiness(
            settings.gbsv_nfl_data_dir,
            thresholds=_hosted_readiness_thresholds(settings),
            board=board_snapshot,
        )
        logger.info("Readiness check elapsed: %.1fs", time.monotonic() - readiness_start)
        if getattr(shared_readiness, "ready", True) is False:
            # Diagnosable from App Insights without reading the snapshot payload.
            logger.warning(
                "READINESS_NOT_READY: blockers=%s",
                "; ".join(getattr(shared_readiness, "blockers", ()))[:2000],
            )
    except (RuntimeError, ValueError) as error:
        logger.warning(
            "Shared snapshot readiness failed, horizons will evaluate individually: %s: %s",
            type(error).__name__,
            safe_error_text(error),
        )
        shared_readiness = None

    # Every horizon reads the same quote window. On the 1-vCore serverless store each
    # latest-quote read was IO-bound (8-15 min), so three horizons took ~1 h and the
    # 7- and 10-day cards trailed the live board. Read each game's quotes once at one
    # shared card time; later horizons reuse them and query only games not yet read.
    shared_store: SharedLatestQuoteReads | None = None
    try:
        shared_store = SharedLatestQuoteReads(
            create_observation_store(settings.gbsv_nfl_data_dir, read_only=True)
        )
    except Exception as error:
        logger.warning(
            "Snapshot rebuild: shared quote store unavailable, horizons read individually: %s",
            safe_error_text(error),
        )
    card_now = datetime.now(UTC)
    results: dict[str, Any] = {"horizons": {}}
    for key in _PICKS_SNAPSHOT_KEYS:
        label = key[1] or "default"
        try:
            horizon_started = time.monotonic()
            body = _build_picks_snapshot_with_ledger_records(
                key,
                settings,
                season,
                ledger_records_for_horizons,
                readiness=shared_readiness,
                observation_store=shared_store,
                now_utc=card_now if shared_store is not None else None,
                board=board_snapshot,
            )
            horizon_elapsed = time.monotonic() - horizon_started
            results["horizons"][label] = {
                "published": body is not None,
                "bytes": len(body or b""),
                "elapsed_s": round(horizon_elapsed, 1),
            }
            logger.info(
                "picks snapshot key=%s published=%s bytes=%d horizon_s=%.1f cumulative_s=%.1f",
                label,
                body is not None,
                len(body or b""),
                horizon_elapsed,
                time.monotonic() - started,
            )
        except Exception:
            logger.exception("picks snapshot failed key=%s", label)
            results["horizons"][label] = {"published": False, "error": "exception"}
    if shared_store is not None:
        results["shared_quote_reads"] = shared_store.stats()
        logger.info("Snapshot rebuild shared quote reads: %s", shared_store.stats())
    results["elapsed_s"] = round(time.monotonic() - started, 1)
    return results


@app.timer_trigger(
    schedule="0 10,40 * * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def picks_snapshot_timer(timer: func.TimerRequest) -> None:
    """Precompute api/nfl/fetch so dashboard reads never pay hydrate+compute.

    Syncs ledger once, shares immutable records across all 3 horizons.
    """
    del timer
    _rebuild_picks_snapshots(Settings())


# ============================================================================
# TIMER-TRIGGERED FUNCTIONS: Scheduled odds capture with concurrency control
# ============================================================================


def _run_board_only_refresh(
    settings: Settings, season: int, container: BlobContainer
) -> func.HttpResponse:
    """Rebuild and acknowledge the exact latest board under the shared writer lease."""
    from gbsv_nfl.concurrency.locks import DistributedLock, LockAcquisitionError, lock_blob_name
    from gbsv_nfl.pipeline.board import _payload_hash, run_prediction_board
    from gbsv_nfl.storage.blob_sync import hydrate_live_observation_store, persist_data_dir

    try:
        lock = DistributedLock(
            cast(Any, container.get_blob_client(lock_blob_name(MODEL_PIPELINE_LOCK_SCOPE))),
            MODEL_PIPELINE_LOCK_SCOPE,
            duration_seconds=60,
        )
        lock.acquire(wait=False)
    except LockAcquisitionError:
        return _json_response(
            {"error": "Pipeline already running", "lock_scope": MODEL_PIPELINE_LOCK_SCOPE},
            status_code=409,
        )
    except Exception as error:
        return _json_response(
            {"error": "Lock unavailable", "detail": safe_error_text(error, limit=200)},
            status_code=503,
        )

    try:
        if settings.store_backend.lower() != "sql" and not hydrate_live_observation_store(
            settings.gbsv_nfl_data_dir, container
        ):
            raise RuntimeError("Failed to hydrate live odds store")
        result = run_prediction_board(
            settings, season, capture_limit=0, unlock_staking=settings.gbsv_nfl_unlock_staking
        )
        latest = settings.gbsv_nfl_data_dir / "predictions" / "latest.json"
        content = latest.read_bytes()
        payload = json.loads(content)
        claimed_hash = payload.pop("board_sha256", None)
        if (
            payload.get("run_id") != result.run_id
            or claimed_hash != result.board_sha256
            or _payload_hash(payload) != result.board_sha256
        ):
            raise RuntimeError("Latest board does not match the completed refresh")
        persisted = persist_data_dir(settings.gbsv_nfl_data_dir, container)
        if latest.read_bytes() != content:
            raise RuntimeError("Latest board changed during publication")
        # Explicitly publish last even when the generic synchronizer reports no
        # changed files. Success means storage acknowledged this exact board.
        container.upload_blob("predictions/latest.json", content)
        # The pick card is served from predictions/picks_snapshot*.json, not latest.json.
        # Rebuild it from this board so a release refresh does not leave the card stale
        # until the :10/:40 timer. A snapshot failure must not roll back a published board.
        try:
            snapshots = _rebuild_picks_snapshots(settings, trigger="board_refresh")
        except Exception as error:
            logger.exception("Pick-card snapshot rebuild after board refresh failed")
            snapshots = {"error": safe_error_text(error, limit=200)}
        return _json_response(
            {
                "status": "executed",
                "mode": "board_only",
                "season": season,
                "run_id": result.run_id,
                "game_count": result.game_count,
                "board_sha256": result.board_sha256,
                "persisted_blob_count": persisted + 1,
                "publication": "published",
                "staking_policy": "PASS",
                "snapshots": snapshots,
            }
        )
    except Exception as error:
        logger.exception("Board-only trigger failed: %s", error)
        return _json_response(
            {"error": "Board refresh failed", "detail": safe_error_text(error, limit=200)},
            status_code=503,
        )
    finally:
        lock.release()


@app.route(route="api/pipeline/quality-refresh", methods=["POST"])
def pipeline_quality_refresh(req: func.HttpRequest) -> func.HttpResponse:
    """Read-only model quality refresh from stored artifacts (no training, no paid odds).
    
    Query parameters:
        season: NFL season (default current)
        
    Returns:
        200: Quality refreshed successfully from artifact
        409: Another pipeline already running (lock held)
        503: No valid prediction artifact exists
        
    Safe for production: uses existing artifacts, never trains, never captures paid odds.
    """
    from gbsv_nfl.concurrency.locks import (
        DistributedLock,
        LockAcquisitionError,
        lock_blob_name,
    )
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.pipeline.quality_refresh import refresh_model_quality_from_artifact
    
    settings = Settings()
    now = datetime.now(UTC)
    
    # Parse parameters
    season_param = req.params.get("season", "").strip()
    season = int(season_param) if season_param else get_current_nfl_season()
    
    # Check prerequisites
    container = open_container()
    if container is None:
        return _json_response(
            {"error": "Blob persistence not configured"},
            status_code=503,
        )
    
    # Distributed lock: prevent concurrent pipeline runs
    lock_scope = MODEL_PIPELINE_LOCK_SCOPE
    lock_blob = lock_blob_name(lock_scope)
    
    try:
        import os
        
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient
        
        account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112
        container_name = settings.gbsv_nfl_blob_container or "gbsv-nfl-data"
        client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112
        
        credential = (
            DefaultAzureCredential(managed_identity_client_id=client_id)
            if client_id
            else DefaultAzureCredential()
        )
        blob_service = BlobServiceClient(
            account_url=f"https://{account}.blob.core.windows.net",
            credential=credential,
        )
        blob_client = blob_service.get_blob_client(container_name, lock_blob)
        
        lock = DistributedLock(blob_client, lock_scope, duration_seconds=60)
        lock.acquire(wait=False)
    except LockAcquisitionError as error:
        logger.warning("Quality refresh lock held: %s", error)
        return _json_response(
            {
                "error": "Pipeline already running",
                "message": "Another model pipeline is in progress",
                "lock_scope": lock_scope,
            },
            status_code=409,
        )
    except Exception as error:
        return _json_response(
            {"error": "Lock unavailable", "detail": safe_error_text(error)},
            status_code=503,
        )
    
    try:
        result = refresh_model_quality_from_artifact(settings, season, now)
        
        # Upload refreshed quality file to blob storage
        from gbsv_nfl.storage.blob_sync import persist_data_dir
        
        try:
            persisted = persist_data_dir(settings.gbsv_nfl_data_dir, container)
            result["persisted_blob_count"] = persisted
        except Exception as error:
            logger.warning("Quality refresh blob upload failed: %s", error)
            result["upload_warning"] = safe_error_text(error, limit=200)
        
        return _json_response(result)
    except RuntimeError as error:
        return _json_response(
            {"error": "No prediction artifact available", "detail": safe_error_text(error)},
            status_code=503,
        )
    except Exception as error:
        logger.exception("Quality refresh failed: %s", error)
        return _json_response(
            {"error": "Quality refresh failed", "detail": safe_error_text(error)},
            status_code=503,
        )
    finally:
        lock.release()


@app.route(route="api/pipeline/trigger", methods=["POST"])
def manual_pipeline_trigger(req: func.HttpRequest) -> func.HttpResponse:
    """Manual model pipeline trigger with idempotency and lock.

    Query parameters:
        season: NFL season (default current)
        mode: 'train' or 'predict' (default 'predict')
        force: Set to 'true' to bypass idempotency (explicit override, logged)
        board_only: Set to 'true' for lean board rebuild (odds hydrate + latest.json)
        sync: Set to 'true' to run inside this request (legacy; killed if >~60 min)

    Returns:
        202: Run queued for model_pipeline_timer, or training deferred (sync=true)
        200: Pipeline completed or idempotent result reused (sync=true)
        409: Another pipeline already running (lock held)
        503: Prerequisites not met, or computation completed but publication failed
    """
    from gbsv_nfl.concurrency.locks import (
        DistributedLock,
        LockAcquisitionError,
        lock_blob_name,
    )
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.pipeline.timers import run_model_pipeline_with_idempotency

    settings = Settings()
    now = datetime.now(UTC)

    # Parse parameters
    season_param = req.params.get("season", "").strip()
    season = int(season_param) if season_param else get_current_nfl_season()
    mode = req.params.get("mode", "predict").strip().lower()
    force = req.params.get("force", "false").lower() == "true"

    if mode not in {"train", "predict"}:
        return _json_response(
            {"error": "mode must be 'train' or 'predict'"},
            status_code=400,
        )

    if force:
        logger.warning(
            "Manual pipeline trigger with force=true: season=%d, mode=%s, initiated_utc=%s",
            season,
            mode,
            now.isoformat(),
        )

    board_only = req.params.get("board_only", "false").lower() == "true"

    from gbsv_nfl.pipeline.training_schedule import STACK_B_ENV, stack_b_enabled

    # Refused before any prerequisite check: the answer does not depend on storage.
    if not board_only and not stack_b_enabled():
        return _json_response(
            {
                "error": "Stack B train/predict runs are retired; nothing serves their output",
                "mode": mode,
                "hint": "use board_only=true to rebuild the board, or set "
                f"{STACK_B_ENV}=true to re-enable Stack B",
            },
            status_code=409,
        )

    # Check prerequisites
    container = open_container()
    if container is None:
        return _json_response(
            {"error": "Blob persistence not configured"},
            status_code=503,
        )

    # The lean refresh has the same lease and durable-publish requirement as the
    # timer. It uses existing observations and never initiates paid odds capture.
    if board_only:
        return _run_board_only_refresh(settings, season, container)


    # Default: queue the run for model_pipeline_timer. A full run (~70 min) cannot
    # finish inside this HTTP call: the front end drops it after ~230 s and Flex
    # drains the instance, killing it 60 min later. sync=true keeps the old path.
    if req.params.get("sync", "false").lower() != "true":
        from gbsv_nfl.pipeline.run_requests import enqueue_request

        try:
            request = enqueue_request(container, mode=mode, season=season, force=force, now=now)
        except Exception as error:
            logger.exception("Failed to queue pipeline request: %s", error)
            return _json_response(
                {
                    "error": "Failed to queue pipeline request",
                    "detail": safe_error_text(error, limit=200),
                },
                status_code=503,
            )
        return _json_response(
            {
                "status": "queued",
                "request_id": request["request_id"],
                "mode": mode,
                "season": season,
                "force": force,
                "status_url": f"/api/pipeline/request?id={request['request_id']}",
                "note": "model_pipeline_timer runs it at the next quiet 15-min tick "
                "(not during daily, kickoff or 6h pregame windows)",
            },
            status_code=202,
        )

    # Distributed lock: prevent concurrent manual + timer triggers
    # Train runs must use a "daily:" key: run_model_pipeline_with_idempotency only
    # trains (and writes a fresh features.json) for daily windows; previously
    # mode=train was silently executed as predict-only.
    window_prefix = "daily:manual" if mode == "train" else f"manual-{mode}"
    window_key = f"{window_prefix}:{season}:{now.strftime('%Y-%m-%d-%H')}"
    lock_scope = MODEL_PIPELINE_LOCK_SCOPE
    lock_blob = lock_blob_name(lock_scope)

    try:
        import os

        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112
        container_name = settings.gbsv_nfl_blob_container or "gbsv-nfl-data"
        client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112

        credential = (
            DefaultAzureCredential(managed_identity_client_id=client_id)
            if client_id
            else DefaultAzureCredential()
        )
        blob_service = BlobServiceClient(
            account_url=f"https://{account}.blob.core.windows.net",
            credential=credential,
        )
        blob_client = blob_service.get_blob_client(container_name, lock_blob)

        lock = DistributedLock(blob_client, lock_scope, duration_seconds=900)
        lock.acquire(wait=False)
    except LockAcquisitionError as error:
        logger.warning("Pipeline trigger lock held: %s", error)
        return _json_response(
            {
                "error": "Pipeline already running",
                "message": "Another model pipeline is in progress",
                "lock_scope": lock_scope,
            },
            status_code=409,
        )
    except Exception as error:
        return _json_response(
            {"error": "Lock unavailable", "detail": safe_error_text(error)},
            status_code=503,
        )

    try:
        result = run_model_pipeline_with_idempotency(
            settings=settings,
            season=season,
            now=now,
            container=container,
            window_key=window_key,
            force=force,
        )

        # The shared runner records publication separately from computation and
        # retries a pending upload before it can return an idempotent success.
        if result.get("status") == "publication_failed":
            from gbsv_nfl.pipeline.timers import _schedule_publication_retry

            _schedule_publication_retry(container, season, now, result)
            return _json_response(result, status_code=503)
        return _json_response(
            result, status_code=202 if result.get("status") == "deferred" else 200
        )
    finally:
        lock.release()


@app.route(route="api/pipeline/request", methods=["GET"])
def pipeline_request_status(req: func.HttpRequest) -> func.HttpResponse:
    """Status of a queued manual pipeline request (?id=<request_id>)."""
    from gbsv_nfl.pipeline.run_requests import get_request_status

    container = open_container()
    if container is None:
        return _json_response({"error": "Blob persistence not configured"}, status_code=503)
    status = get_request_status(container, req.params.get("id", "").strip())
    if status is None:
        return _json_response({"error": "request not found"}, status_code=404)
    return _json_response(status)


@app.route(route="api/odds/capture", methods=["POST"])
def manual_odds_capture(req: func.HttpRequest) -> func.HttpResponse:
    """Manual odds capture endpoint with idempotency and lock.

    Query parameters:
        season: NFL season (default 2026)
        max_events: Maximum events to capture (default from settings)
        force: Set to 'true' to bypass idempotency (explicit override, logged)

    Returns:
        200: Capture completed or idempotent result reused
        409: Another capture already running (lock held)
        503: Prerequisites not met (API key, blob storage)
    """
    from gbsv_nfl.concurrency.locks import (
        DistributedLock,
        LockAcquisitionError,
        lock_blob_name,
        lock_scope_key,
    )
    from gbsv_nfl.pipeline.timers import run_odds_capture_with_idempotency

    settings = Settings()
    now = datetime.now(UTC)

    # Parse parameters
    season = int(req.params.get("season", "2026"))
    force = req.params.get("force", "false").lower() == "true"

    if force:
        logger.warning(
            "Manual odds capture with force=true: season=%d, initiated_utc=%s",
            season,
            now.isoformat(),
        )

    # Check prerequisites
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        return _json_response(
            {"error": "The Odds API key not configured"},
            status_code=503,
        )

    container = open_container()
    if container is None:
        return _json_response({"error": "Blob persistence not configured"}, status_code=503)

    # Distributed lock: prevent concurrent manual + timer triggers
    lock_scope = lock_scope_key("odds-capture", str(season), now.strftime("%Y-%m-%d-%H"))
    lock_blob = lock_blob_name(lock_scope)

    try:
        import os

        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112 - Azure Functions official connection binding name
        container_name = settings.gbsv_nfl_blob_container or "gbsv-nfl-data"
        client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112 - Azure Functions official connection binding name

        credential = (
            DefaultAzureCredential(managed_identity_client_id=client_id)
            if client_id
            else DefaultAzureCredential()
        )
        blob_service = BlobServiceClient(
            account_url=f"https://{account}.blob.core.windows.net",
            credential=credential,
        )
        blob_client = blob_service.get_blob_client(container_name, lock_blob)

        lock = DistributedLock(blob_client, lock_scope, duration_seconds=300)
        lock.acquire(wait=False)
    except LockAcquisitionError as error:
        logger.warning("Odds capture lock held: %s", error)
        return _json_response(
            {
                "error": "Capture already running",
                "message": "Another odds capture is in progress for this window",
                "lock_scope": lock_scope,
            },
            status_code=409,
        )
    except Exception as error:
        return _json_response(
            {"error": "Lock unavailable", "detail": safe_error_text(error)},
            status_code=503,
        )

    try:
        result = run_odds_capture_with_idempotency(settings, season, now, container, force)
        return _json_response(result)
    finally:
        lock.release()


def _capture_odds_before_pregame_refresh(settings: Settings, now: datetime) -> None:
    """Force a fresh odds pull right before the T-6h / T-90min refreshes and at close.

    Odds polling is hourly; this keeps pregame boards on fresh quotes. Never raises.
    """
    try:
        from gbsv_nfl.ingestion.scheduled_odds import pregame_odds_checkpoint
        from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
        from gbsv_nfl.providers.nflverse import NflverseSchedules
        from gbsv_nfl.storage.raw import RawObjectStore

        season = get_current_nfl_season()
        records = (
            NflverseSchedules(RawObjectStore(settings.gbsv_nfl_data_dir)).fetch(season).records
        )
        reason = pregame_odds_checkpoint(now, records)
        if reason is None:
            return
        logger.info("PREGAME_ODDS_CAPTURE: %s", reason)
        _run_scheduled_odds_ingestion(force_reason=reason)
    except Exception as error:
        logger.warning("Pregame odds capture failed (board refresh continues): %s", error)


def _acquire_model_lock(settings: Settings, lock_scope: str, label: str) -> Any:
    """Renewable blob lease for a model timer, or None when held/unavailable."""
    from gbsv_nfl.concurrency.locks import (
        DistributedLock,
        LockAcquisitionError,
        lock_blob_name,
    )

    lock_blob = lock_blob_name(lock_scope)
    try:
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112 - Azure Functions official connection binding name
        container_name = settings.gbsv_nfl_blob_container or "gbsv-nfl-data"
        client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112 - Azure Functions official connection binding name

        credential = (
            DefaultAzureCredential(managed_identity_client_id=client_id)
            if client_id
            else DefaultAzureCredential()
        )
        blob_service = BlobServiceClient(
            account_url=f"https://{account}.blob.core.windows.net",
            credential=credential,
        )
        blob_client = blob_service.get_blob_client(container_name, lock_blob)

        lock = DistributedLock(blob_client, lock_scope, duration_seconds=900)
        lock.acquire(wait=False)
        return lock
    except LockAcquisitionError as error:
        logger.info("%s skipped: lock held: %s", label, error)
        return None
    except Exception as error:
        logger.exception("%s failed to acquire lock: %s", label, error)
        return None


@app.timer_trigger(
    schedule="0 */15 * * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def model_pipeline_timer(timer: func.TimerRequest) -> None:
    """Scoring timer, every 15 minutes: odds capture and board refreshes.

    Default (Stack B retired, ADR_RETIRE_STACK_B): board work only. That is the 6 h
    pregame board refresh (covers every kickoff window) and the stale/missing-board
    refresh. A failed refresh fails the tick. No model pipeline or training runs, and
    queued train/predict requests are marked ``rejected``.

    With ``GBSV_NFL_STACK_B_ENABLED=true`` (rollback) the kickoff/daily/refresh pipeline
    windows run as before. With decoupled training (``GBSV_NFL_DECOUPLED_TRAINING``)
    this timer still never trains: the daily window and queued train requests run on
    ``model_train_timer``; a stale cached model is served and a train is queued.

    ``NFL_BATCH_RUNNER=aca`` starts the model Container Apps Job instead of running
    the body in-process; the job runs :func:`run_model_pipeline_once` under the
    same ``model-pipeline`` lease and writes the same blobs. Default: in-process.
    """
    from gbsv_nfl.batch.aca_runner import batch_runner

    if batch_runner() == "aca":
        _dispatch_or_fallback("model", "Model pipeline timer", run_model_pipeline_once)
        return
    run_model_pipeline_once()


def run_model_pipeline_once(*, runner: str = "function") -> str:
    """One scoring tick (windows, pregame odds checkpoint, board) under the lease.

    Shared by the Functions timer and the ``model`` Container Apps Job. Returns
    ``"succeeded"``, ``"lock_held"`` or ``"skipped"``; raises on failure.
    """
    from gbsv_nfl.pipeline.timers import check_and_run_model_pipeline_windows

    settings = Settings()
    now = datetime.now(UTC)
    started = time.monotonic()

    logger.info("Model pipeline timer fired: %s runner=%s", now.isoformat(), runner)

    container = open_container()
    if container is None:
        logger.warning("Model pipeline timer skipped: blob persistence not configured")
        return "skipped"

    lock = _acquire_model_lock(settings, MODEL_PIPELINE_LOCK_SCOPE, "Model pipeline timer")
    if lock is None:
        record_model_run_duration(
            "model_pipeline_timer", time.monotonic() - started, status="lock_held"
        )
        return "lock_held"

    status = "failed"
    windows: int | None = None
    try:
        _capture_odds_before_pregame_refresh(settings, now)
        result = check_and_run_model_pipeline_windows(settings, now, container, force=False)
        windows = int(result["windows_detected"])
        status = "succeeded"
        logger.info(
            "Model pipeline timer complete: windows_detected=%d",
            result["windows_detected"],
        )
        return status
    except Exception as error:
        logger.error(
            "PIPELINE_TIMER_FAILED: Critical failure in model pipeline timer execution. "
            "Board serving stale predictions. error=%s",
            error,
            exc_info=True,
            extra={
                "custom_dimensions": {
                    "alert": "pipeline_timer_failure",
                    "severity": "critical",
                }
            },
        )
        raise  # Re-raise to trigger App Insights alert
    finally:
        lock.release()
        record_model_run_duration(
            "model_pipeline_timer", time.monotonic() - started, status=status, windows=windows
        )


@app.timer_trigger(
    schedule="0 20 * * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def model_train_timer(timer: func.TimerRequest) -> None:
    """Training timer (hourly at :20): daily train window and queued train requests.

    Separate ``model-train`` lease, so a 35-45 min train never blocks the 15-minute
    scoring timer. Skips the train when the checkpoint's input signature is
    unchanged; deferred trains resume from the blob train checkpoint next hour.

    ``NFL_BATCH_RUNNER=aca`` starts the train Container Apps Job (2 vCPU / 4 GiB)
    instead; it runs :func:`run_model_training_once` under the same lease.
    """
    from gbsv_nfl.batch.aca_runner import batch_runner
    from gbsv_nfl.pipeline.training_schedule import decoupled_training_enabled, stack_b_enabled

    if not stack_b_enabled():
        # Checked before dispatch so the train Container Apps Job is never started.
        logger.info("Model train timer skipped: Stack B retired (GBSV_NFL_STACK_B_ENABLED)")
        return
    if not decoupled_training_enabled():
        logger.info("Model train timer skipped: decoupled training disabled")
        return
    if batch_runner() == "aca":
        _dispatch_or_fallback("train", "Model train timer", run_model_training_once)
        return
    run_model_training_once()


def run_model_training_once(*, runner: str = "function") -> str:
    """One training tick under the ``model-train`` lease (Functions timer or train job).

    Returns ``"succeeded"``, ``"lock_held"`` or ``"skipped"``; raises on failure.
    """
    from gbsv_nfl.pipeline.timers import check_and_run_model_training
    from gbsv_nfl.pipeline.training_schedule import (
        MODEL_TRAIN_LOCK_SCOPE,
        decoupled_training_enabled,
        stack_b_enabled,
    )

    if not stack_b_enabled():
        logger.info("Model training skipped: Stack B retired (GBSV_NFL_STACK_B_ENABLED)")
        return "skipped"
    if not decoupled_training_enabled():
        logger.info("Model train timer skipped: decoupled training disabled")
        return "skipped"
    settings = Settings()
    now = datetime.now(UTC)
    started = time.monotonic()
    logger.info("Model train timer fired: %s runner=%s", now.isoformat(), runner)
    container = open_container()
    if container is None:
        logger.warning("Model train timer skipped: blob persistence not configured")
        return "skipped"
    lock = _acquire_model_lock(settings, MODEL_TRAIN_LOCK_SCOPE, "Model train timer")
    if lock is None:
        return "lock_held"
    status = "failed"
    windows: int | None = None
    try:
        result = check_and_run_model_training(settings, now, container)
        windows = int(result["windows_detected"])
        status = "succeeded"
        logger.info("Model train timer complete: windows_detected=%d", windows)
        return status
    except Exception as error:
        logger.error(
            "PIPELINE_TRAIN_TIMER_FAILED: error=%s",
            safe_error_text(error),
            exc_info=True,
            extra={"custom_dimensions": {"alert": "pipeline_timer_failure"}},
        )
        raise
    finally:
        lock.release()
        record_model_run_duration(
            "model_train_timer", time.monotonic() - started, status=status, windows=windows
        )


MODEL_REFIT_LOCK_SCOPE = "model-refit"
MODEL_REFIT_ENABLED_ENV = "GBSV_NFL_REFIT_ENABLED"


def model_refit_enabled() -> bool:
    """Weekly shadow refit switch (default on; ``false`` stops new refit job starts)."""
    return os.environ.get(MODEL_REFIT_ENABLED_ENV, "true").strip().lower() != "false"


@app.timer_trigger(
    schedule="0 17 12 * * 2", arg_name="timer", run_on_startup=False, use_monitor=False
)
def model_refit_timer(timer: func.TimerRequest) -> None:
    """Weekly shadow refit (Tuesday 12:17 UTC: after Monday Night Football and the overnight
    nflverse update). Starts the ``refit`` run of the idle train Container Apps Job
    (``azcaj-train-*``; ``infra/aca/jobs.bicep`` runs kind ``refit`` there while Stack B is
    retired). Never runs in-process: the refit needs the job's 2 vCPU / 4 GiB / 3 h.

    The refit only writes a candidate and its evaluation to ``models/registry``; it never
    changes the served coefficients (``models/registry/active.json``) unless
    ``GBSV_NFL_REFIT_AUTO_PROMOTE=true`` is set on the job (default off).
    """
    del timer
    from gbsv_nfl.pipeline.training_schedule import stack_b_enabled

    if not model_refit_enabled():
        logger.info("MODEL_REFIT_SKIPPED: %s=false", MODEL_REFIT_ENABLED_ENV)
        return
    if stack_b_enabled():
        # The train job runs Stack B training again (rollback); it does not run refits then.
        logger.info("MODEL_REFIT_SKIPPED: train job reserved for Stack B (Stack B enabled)")
        return
    _dispatch_batch_job("refit", "Model refit timer")


def run_model_refit_once(*, runner: str = "function") -> str:
    """One shadow refit under the ``model-refit`` lease (the ``refit`` batch kind).

    Returns ``"succeeded"``, ``"lock_held"`` or ``"skipped"``; raises on failure.
    """
    import shutil

    from gbsv_nfl.models.refit_job import run_refit

    settings = Settings()
    started = time.monotonic()
    logger.info("Model refit fired: %s runner=%s", datetime.now(UTC).isoformat(), runner)
    container = open_container()
    if container is None:
        logger.warning("MODEL_REFIT_SKIPPED: blob persistence not configured")
        return "skipped"
    lock = _acquire_model_lock(settings, MODEL_REFIT_LOCK_SCOPE, "Model refit")
    if lock is None:
        return "lock_held"
    status = "failed"
    work_dir = settings.gbsv_nfl_data_dir / "refit"
    try:
        summary = run_refit(container, work_dir=work_dir)
        status = "succeeded"
        logger.info(
            "Model refit complete: candidate=%s promotable=%s promoted=%s",
            summary.get("version"),
            summary.get("promotable"),
            summary.get("promoted"),
        )
        return status
    except Exception as error:
        logger.error(
            "MODEL_REFIT_FAILED: error=%s",
            safe_error_text(error),
            exc_info=True,
            extra={"custom_dimensions": {"alert": "model_refit_failure"}},
        )
        raise
    finally:
        lock.release()
        shutil.rmtree(work_dir, ignore_errors=True)
        record_model_run_duration("model_refit", time.monotonic() - started, status=status)


def _dispatch_or_fallback(kind: str, label: str, run_in_process: Any) -> None:
    """Start the job; if the dispatch itself cannot run (config, ARM, permission), run
    the body in-process under the same lease so serving never stops, then raise so the
    timer-failure alert reports the broken dispatch."""
    from gbsv_nfl.batch.aca_runner import BatchJobFailedError

    try:
        _dispatch_batch_job(kind, label)
        return
    except BatchJobFailedError:
        raise
    except Exception as error:
        logger.error(
            "BATCH_DISPATCH_FAILED: %s could not start the %s job (%s); running in-process",
            label,
            kind,
            safe_error_text(error),
            extra={"custom_dimensions": {"alert": "pipeline_timer_failure"}},
        )
        dispatch_error = error
    run_in_process()
    raise RuntimeError(f"{label}: Container Apps dispatch failed; ran in-process") from (
        dispatch_error
    )


@app.route(route="api/admin/batch-preflight", methods=["GET"])
def admin_batch_preflight(req: func.HttpRequest) -> func.HttpResponse:
    """Read-only Container Apps cutover check (names and statuses only; starts nothing)."""
    del req
    from gbsv_nfl.batch.aca_runner import batch_preflight

    report = batch_preflight()
    return _json_response(report, 200 if report.get("ok") else 503)


def _dispatch_batch_job(kind: str, label: str) -> None:
    """Start the ``kind`` Container Apps Job (NFL_BATCH_RUNNER=aca) and return.

    Skips when an execution is still running (the job's blob lease is the real
    guard). Raises after starting when the previous execution failed, so the
    existing ``nfl-gbsv-timer-failures`` alert (failed ``*_timer`` requests) fires
    for job failures exactly as it does for in-process failures. An execution whose
    container finished its body (completion marker) is not a failure; the model job
    raises only on ``CONSECUTIVE_FAILURES_TO_ALERT`` consecutive failures and logs a
    single one as ``BATCH_JOB_SINGLE_FAILURE`` (WARNING).
    """
    from gbsv_nfl.batch.aca_runner import BatchJobFailedError, dispatch_batch_job

    result = dispatch_batch_job(kind)
    logger.info(
        "%s dispatched to Container Apps: action=%s job=%s execution=%s previous=%s",
        label,
        result.get("action"),
        result.get("job"),
        result.get("execution"),
        result.get("previous_status"),
    )
    if result.get("action") == "started" and result.get("previous_status") == "Failed":
        from gbsv_nfl.batch.aca_runner import (
            CONSECUTIVE_FAILURES_TO_ALERT,
            MARKER_ABSENT,
            MARKER_COMPLETED,
            completed_despite_failure,
            completion_state,
        )

        previous = result.get("previous_execution")
        container = open_container()
        marker = completed_despite_failure(container, kind, previous)
        if marker is not None:
            # The platform marked it Failed, but its container finished the body (it wrote
            # the completion marker naming that execution): not a job failure.
            logger.warning(
                "BATCH_JOB_PLATFORM_FAILED_BUT_COMPLETED: %s previous %s execution %s "
                "status=%s finished_at=%s",
                label,
                kind,
                previous,
                marker.get("status"),
                marker.get("finished_at_utc"),
            )
            return
        if CONSECUTIVE_FAILURES_TO_ALERT.get(kind, 1) >= 2:
            earlier = result.get("earlier_execution")
            state = (
                completion_state(container, kind, earlier)[0]
                if result.get("earlier_status") == "Failed"
                else MARKER_COMPLETED
            )
            if result.get("history_ambiguous") or state not in (MARKER_ABSENT, MARKER_COMPLETED):
                # Unknown history (tied start times, unreadable marker): no page on this tick.
                # A broken job fails again next tick and is evaluated afresh.
                logger.warning(
                    "BATCH_JOB_FAILURE_HISTORY_UNKNOWN: %s previous %s execution %s failed; "
                    "the one before it (%s) could not be classified (ambiguous=%s, marker=%s)",
                    label,
                    kind,
                    previous,
                    earlier,
                    result.get("history_ambiguous"),
                    state,
                )
                return
            earlier_failed = state == MARKER_ABSENT
            if not earlier_failed:
                logger.warning(
                    "BATCH_JOB_SINGLE_FAILURE: %s previous %s execution %s failed; the one "
                    "before it (%s, %s) did not, so no alert until %d in a row",
                    label,
                    kind,
                    previous,
                    earlier,
                    result.get("earlier_status"),
                    CONSECUTIVE_FAILURES_TO_ALERT[kind],
                )
                return
        raise BatchJobFailedError(
            f"{label}: previous {kind} job execution "
            f"{result.get('previous_execution')} failed (new execution started)"
        )


# ============================================================================
# TIMER: Post-game ledger enrichment (closing lines + grading)
# ============================================================================


@app.timer_trigger(
    schedule="0 45 9 * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def post_game_enrichment_timer(timer: func.TimerRequest) -> None:
    """Daily closing-line attachment and grading, independent of the training budget.

    The daily model pipeline skips enrichment when training consumes its budget
    (POST_GAME_ENRICHMENT_SKIPPED), which left completed games without closing lines.
    The ledger's own distributed lock serialises this with any in-pipeline run.

    This timer is also the only place 1H/1Q ledger records are graded (from nflverse
    play-by-play). The season's pbp file is fetched once per run, and only while some
    final game still has an ungraded 1H/1Q record; a game whose pbp is not published yet
    is graded on a later run. A pbp failure is reported and never blocks FG grading.
    """
    del timer
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.pipeline.post_game import enrich_completed_games

    settings = Settings()
    try:
        result = enrich_completed_games(
            settings.gbsv_nfl_data_dir,
            season=get_current_nfl_season(),
            lookback_days=10,
            grade_periods=True,
        )
        logger.info("POST_GAME_ENRICHMENT_TIMER: %s", result)
    except Exception as error:
        logger.warning("POST_GAME_ENRICHMENT_TIMER failed: %s", safe_error_text(error))


# ============================================================================
# TIMER: live stats-only accuracy tracker (daily, read-only on predictions)
# ============================================================================


@app.timer_trigger(
    schedule="0 50 11 * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def stats_accuracy_timer(timer: func.TimerRequest) -> None:
    """Score the last pre-kickoff stats prediction of every final game this season."""
    del timer
    from gbsv_nfl.evaluation.realized_outcomes import build_realized_outcomes
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.providers.nflverse_pbp import NflversePlayByPlay
    from gbsv_nfl.storage.raw import RawObjectStore
    from gbsv_nfl.tracking.stats_accuracy import update_tracker

    container = open_container()
    if container is None:
        logger.warning("STATS_ACCURACY skipped: blob persistence not configured")
        return
    try:
        settings = Settings()
        season = get_current_nfl_season()
        schedule = NflverseSchedules(RawObjectStore(settings.gbsv_nfl_data_dir)).fetch(season)
        finals: list[dict[str, Any]] = [
            {
                "game_id": r.game.game_id,
                "week": r.game.week,
                "kickoff_utc": r.game.scheduled_start_utc,
                "home_score": r.home_score,
                "away_score": r.away_score,
            }
            for r in schedule.records
            if r.home_score is not None and r.away_score is not None
        ]
        # Period outcomes are labels only. A delayed PBP release must not stop FG scoring.
        if finals:
            try:
                boxes = NflversePlayByPlay(RawObjectStore(settings.gbsv_nfl_data_dir)).fetch(
                    season
                )
                realized = build_realized_outcomes(schedule.records, boxes, seasons=(season,))
                for final in finals:
                    outcome = realized.outcomes.get(str(final["game_id"]))
                    if outcome is not None:
                        final["period_scores"] = {
                            "1H": {"home_score": outcome.h1_home, "away_score": outcome.h1_away},
                            "1Q": {"home_score": outcome.q1_home, "away_score": outcome.q1_away},
                        }
            except Exception as error:
                logger.warning("STATS_ACCURACY_PERIODS unavailable: %s", safe_error_text(error))
        client: Any = container.container_client

        def list_names(prefix: str) -> list[str]:
            return [
                n
                for n in client.list_blob_names(name_starts_with=prefix)
                if n.endswith("board.json")
            ]

        result = update_tracker(
            season=season,
            finals=finals,
            list_names=list_names,
            download=container.download_blob,
            upload=container.upload_blob,
        )
        logger.info("STATS_ACCURACY: %s", result)
    except Exception as error:
        logger.warning("STATS_ACCURACY failed: %s", safe_error_text(error))


# ============================================================================
# TIMER: live model health + evidence-driven fire status (daily, read-only on the ledger)
# ============================================================================


@app.timer_trigger(
    schedule="0 5 12 * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def model_health_timer(timer: func.TimerRequest) -> None:
    """Daily live model health (12:05 UTC, after post-game grading and the stats tracker).

    Reads the ledger, the archived boards and ``predictions/latest.json``; writes
    ``models/health/latest.json`` (+ history) and ``models/health/fire_status.json`` (read by
    the next board build) and logs one ``MODEL_HEALTH:`` line (WARNING on a breach). Never
    writes the ledger and never changes staking. A failure raises so the timer-failure alert
    fires.
    """
    del timer
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.tracking.ledger import BetRecordStore
    from gbsv_nfl.tracking.model_health import run_model_health

    container = open_container()
    if container is None:
        logger.warning("MODEL_HEALTH skipped: blob persistence not configured")
        return
    settings = Settings()
    ledger = BetRecordStore(settings.gbsv_nfl_data_dir)
    client: Any = container.container_client

    def list_names(prefix: str) -> list[str]:
        return [
            n for n in client.list_blob_names(name_starts_with=prefix) if n.endswith("board.json")
        ]

    loaded: dict[str, Any] = {}

    def read_records(season: int) -> list[Any]:
        # One strict ledger download per run (both seasons come from the same copy).
        if "all" not in loaded:
            loaded["all"] = ledger.read_records_strict(None)[0]
        return [r for r in loaded["all"] if r.season == season]

    try:
        run_model_health(
            container,
            season=get_current_nfl_season(),
            read_records=read_records,
            list_names=list_names,
        )
    except Exception as error:
        logger.error(
            "MODEL_HEALTH_FAILED: %s",
            safe_error_text(error),
            exc_info=True,
            extra={"custom_dimensions": {"alert": "model_health_failure"}},
        )
        raise


# ============================================================================
# TIMER: ~T-24h wind/weather forecast capture (durable, one per game)
# ============================================================================


@app.timer_trigger(
    schedule="0 25 * * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def pregame_weather_timer(timer: func.TimerRequest) -> None:
    """Store each game's Visual Crossing forecast once, about 24 h before kickoff."""
    del timer
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.pipeline.pregame_weather import capture_pregame_weather, make_fetcher
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.storage.raw import RawObjectStore

    settings = Settings()
    key = settings.virtual_crossing_api_key
    if key is None or not key.get_secret_value():
        logger.info("PREGAME_WEATHER skipped: VIRTUAL_CROSSING_API_KEY not configured")
        return
    container = open_container()
    if container is None:
        logger.warning("PREGAME_WEATHER skipped: blob persistence not configured")
        return
    try:
        raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
        schedule = NflverseSchedules(raw_store).fetch(get_current_nfl_season())
        summary = capture_pregame_weather(
            schedule.records,
            container=container,
            fetcher=make_fetcher(key.get_secret_value(), raw_store),
        )
        logger.info("PREGAME_WEATHER: %s", summary)
    except Exception as error:
        logger.warning("PREGAME_WEATHER failed: %s", safe_error_text(error))
        return
    # Games entering the 7-day forecast window get a forecast within the hour, and
    # forecasts older than FILL_REFRESH_AFTER are re-fetched. The board owns this, so
    # forecasts keep refreshing without the model-pipeline (Stack B) weather stage.
    from gbsv_nfl.pipeline.forecast_weather import FILL_REFRESH_AFTER, fill_missing_forecasts
    from gbsv_nfl.providers.virtual_crossing import VirtualCrossing

    try:
        fill = fill_missing_forecasts(
            schedule.records,
            data_dir=settings.gbsv_nfl_data_dir,
            container=container,
            # A 1 h response cache: a refresh must hit the API, not replay a cached
            # copy of the forecast it is replacing under a new ingestion time.
            fetcher=VirtualCrossing(
                key.get_secret_value(), raw_store, cache_ttl=timedelta(hours=1)
            ),
            refresh_after=FILL_REFRESH_AFTER,
        )
        logger.info("WEATHER_FILL: %s", fill)
    except Exception as error:
        logger.warning("WEATHER_FILL failed: %s", safe_error_text(error))


# ============================================================================
# TIMER: dated, immutable all-team roster snapshots (daily + pre-kickoff)
# ============================================================================


@app.timer_trigger(
    schedule="0 35 * * * *", arg_name="timer", run_on_startup=False, use_monitor=False
)
def roster_snapshot_timer(timer: func.TimerRequest) -> None:
    """Hourly check; writes rosters/snapshots/YYYY-MM-DD/HHMMSSZ.json when one is due.

    Due once per UTC day, plus the run 30-90 min before any kickoff. Data capture only:
    no model reads these snapshots yet (see docs/data_contracts/MODEL_OUTPUTS.md).
    """
    del timer
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.storage.raw import RawObjectStore
    from gbsv_nfl.storage.roster_snapshots import run_scheduled_capture
    from gbsv_nfl.telemetry import create_resilient_instrumented_client

    container = open_container()
    if container is None:
        logger.warning("ROSTER_SNAPSHOT skipped: blob persistence not configured")
        return
    try:
        settings = Settings()
        season = get_current_nfl_season()
        try:
            records = NflverseSchedules(RawObjectStore(settings.gbsv_nfl_data_dir)).fetch(
                season
            ).records
            kickoffs = [r.game.scheduled_start_utc for r in records]
        except Exception as error:  # schedule outage: daily capture still runs
            logger.warning("ROSTER_SNAPSHOT schedule unavailable: %s", safe_error_text(error))
            kickoffs = []
        client = create_resilient_instrumented_client(
            timeout=60.0,
            max_retries=3,
            follow_redirects=True,
            headers={"User-Agent": "gbsv-nfl-roster-snapshots/0.1"},
        )

        def get(url: str) -> bytes:
            response = client.get(url)
            response.raise_for_status()
            return response.content

        blob_client: Any = container.container_client
        result = run_scheduled_capture(
            container,
            get,
            lambda prefix: list(blob_client.list_blob_names(name_starts_with=prefix)),
            season=season,
            kickoffs_utc=kickoffs,
        )
        logger.info("ROSTER_SNAPSHOT: %s", result)
    except Exception as error:
        logger.warning("ROSTER_SNAPSHOT failed: %s", safe_error_text(error))
