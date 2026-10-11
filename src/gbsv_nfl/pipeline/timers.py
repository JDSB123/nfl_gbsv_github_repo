"""Timer-triggered pipeline orchestration with distributed locks and idempotency."""

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from azure.storage.blob import BlobServiceClient

from gbsv_nfl.concurrency.idempotency import (
    IdempotencyRecord,
    IdempotencyTracker,
    odds_capture_key,
)
from gbsv_nfl.concurrency.locks import (
    DistributedLock,
    LockAcquisitionError,
    lock_blob_name,
)
from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshots
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)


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

    tracker = IdempotencyTracker(container)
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
    obs_store = ObservationStore(settings.gbsv_nfl_data_dir)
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
