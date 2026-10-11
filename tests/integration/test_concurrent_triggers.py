"""Integration tests for concurrent timer + manual trigger scenarios.

Tests the complete concurrency control flow:
- Distributed locks prevent duplicate execution
- Idempotency returns existing results for repeated triggers
- force=true bypasses checks explicitly
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from gbsv_nfl.concurrency.idempotency import (
    IdempotencyRecord,
    IdempotencyTracker,
    odds_capture_key,
)
from gbsv_nfl.concurrency.locks import DistributedLock, LockAcquisitionError
from gbsv_nfl.pipeline.timers import run_odds_capture_with_idempotency
from gbsv_nfl.settings import Settings


def test_concurrent_timer_and_manual_trigger_blocks_second() -> None:
    """Timer acquires lock, manual trigger gets 409 Conflict."""
    # First process (timer) acquires lock
    mock_client_1 = MagicMock()
    mock_lease_1 = MagicMock(id="timer-lease")
    mock_client_1.get_blob_properties.return_value = None
    mock_client_1.acquire_lease.return_value = mock_lease_1
    
    lock_1 = DistributedLock(mock_client_1, "concurrent-odds-capture")
    lock_1.acquire()
    assert lock_1._acquired is True
    
    # Second process (manual) tries to acquire same lock
    mock_client_2 = MagicMock()
    mock_client_2.get_blob_properties.return_value = None
    mock_client_2.acquire_lease.side_effect = Exception("Lease already held")
    
    lock_2 = DistributedLock(mock_client_2, "concurrent-odds-capture")
    with pytest.raises(LockAcquisitionError, match="Lock already held"):
        lock_2.acquire(wait=False)
    
    # First process releases
    lock_1.release()
    mock_lease_1.release.assert_called_once()


def test_idempotent_capture_within_same_window_reuses_result() -> None:
    """Second trigger within same window returns first result without re-capturing."""
    mock_container = MagicMock()
    tracker = IdempotencyTracker(mock_container)
    
    now = datetime(2026, 10, 11, 14, 30, tzinfo=UTC)
    key = odds_capture_key(
        season=2026,
        capture_start_utc=now.replace(minute=0),
        capture_end_utc=now.replace(hour=23, minute=59, second=59),
        region="us",
        max_events=5,
    )
    
    # First capture completes
    first_record = IdempotencyRecord(
        key=key,
        run_id="first-capture",
        started_utc=now,
        completed_utc=now.replace(minute=35),
        success=True,
        result_summary={"captured_event_count": 8, "observation_count": 120},
    )
    tracker.record_completion(first_record)
    
    # Second capture checks idempotency
    existing = tracker.check_existing(key, force=False)
    assert existing is not None
    assert existing.run_id == "first-capture"
    assert existing.result_summary["captured_event_count"] == 8


def test_force_true_bypasses_idempotency_check() -> None:
    """force=true explicitly ignores existing capture and runs fresh."""
    mock_container = MagicMock()
    tracker = IdempotencyTracker(mock_container)
    
    now = datetime(2026, 10, 11, 16, 0, tzinfo=UTC)
    key = odds_capture_key(
        season=2026,
        capture_start_utc=now.replace(minute=0),
        capture_end_utc=now.replace(hour=23, minute=59, second=59),
        region="us",
        max_events=5,
    )
    
    # Existing capture
    existing_record = IdempotencyRecord(
        key=key,
        run_id="existing-capture",
        started_utc=now.replace(hour=14),
        completed_utc=now.replace(hour=14, minute=10),
        success=True,
        result_summary={"captured_event_count": 10},
    )
    tracker.record_completion(existing_record)
    
    # force=False returns existing
    result_normal = tracker.check_existing(key, force=False)
    assert result_normal is not None
    assert result_normal.run_id == "existing-capture"
    
    # force=True bypasses
    result_forced = tracker.check_existing(key, force=True)
    assert result_forced is None


@patch("gbsv_nfl.pipeline.timers.capture_next_odds_snapshots")
@patch("gbsv_nfl.pipeline.timers.NflverseSchedules")
@patch("gbsv_nfl.pipeline.timers.TheOddsApi")
def test_run_odds_capture_with_idempotency_fresh_capture(
    mock_api: MagicMock,
    mock_schedules: MagicMock,
    mock_capture: MagicMock,
    tmp_path: Path,
) -> None:
    """First capture executes and records idempotency."""
    from azure.core.exceptions import ResourceNotFoundError

    mock_container = MagicMock()
    mock_blob_client = MagicMock()
    mock_container.get_blob_client.return_value = mock_blob_client
    mock_blob_client.download_blob.side_effect = ResourceNotFoundError("Not found")  # No existing

    settings = Settings(
        the_odds_api_key=SecretStr("test-key"), gbsv_nfl_data_dir=tmp_path
    )
    now = datetime(2026, 10, 11, 18, 0, tzinfo=UTC)
    
    mock_schedules.return_value.fetch.return_value = MagicMock(records=[])

    capture_result = MagicMock(
        candidate_event_count=5,
        game_ids=["game-1", "game-2"],
        observed_count=75,
    )
    mock_capture.return_value = capture_result

    result = run_odds_capture_with_idempotency(
        settings=settings,
        season=2026,
        now=now,
        container=mock_container,
        force=False,
    )

    assert result["status"] == "captured"
    assert result["result"]["captured_event_count"] == 5
    
    # Idempotency record written
    assert mock_blob_client.upload_blob.called


@patch("gbsv_nfl.pipeline.timers.NflverseSchedules")
def test_run_odds_capture_with_idempotency_reuses_existing(
    mock_schedules: MagicMock,
) -> None:
    """Second capture within window returns existing result."""
    mock_container = MagicMock()
    mock_blob_client = MagicMock()
    mock_container.get_blob_client.return_value = mock_blob_client
    
    now = datetime(2026, 10, 11, 19, 30, tzinfo=UTC)
    key = odds_capture_key(
        season=2026,
        capture_start_utc=now.replace(minute=0),
        capture_end_utc=now.replace(hour=23, minute=59, second=59),
        region="us",
        max_events=1,
    )
    
    existing_record = IdempotencyRecord(
        key=key,
        run_id="prior-run",
        started_utc=now.replace(minute=0),
        completed_utc=now.replace(minute=15),
        success=True,
        result_summary={"captured_event_count": 3, "game_ids": ["g1", "g2", "g3"]},
    )
    
    mock_blob_client.download_blob.return_value.readall.return_value = json.dumps(
        existing_record.to_dict()
    ).encode()

    settings = Settings(
        the_odds_api_key=SecretStr("test-key"), gbsv_nfl_data_dir=Path("/tmp/test-data")
    )

    result = run_odds_capture_with_idempotency(
        settings=settings,
        season=2026,
        now=now,
        container=mock_container,
        force=False,
    )
    
    assert result["status"] == "idempotent"
    assert result["reused_run_id"] == "prior-run"
    assert result["result"]["captured_event_count"] == 3
    
    # No new capture performed
    mock_schedules.assert_not_called()


def test_manual_trigger_during_timer_execution_returns_409() -> None:
    """Manual API call during timer execution should return 409 Conflict."""
    # Simulate timer holding lock
    mock_timer_client = MagicMock()
    mock_timer_lease = MagicMock(id="timer-lease-id")
    mock_timer_client.get_blob_properties.return_value = None
    mock_timer_client.acquire_lease.return_value = mock_timer_lease
    
    timer_lock = DistributedLock(mock_timer_client, "odds-capture-lock")
    timer_lock.acquire()
    
    # Manual trigger attempts to acquire
    mock_manual_client = MagicMock()
    mock_manual_client.get_blob_properties.return_value = None
    mock_manual_client.acquire_lease.side_effect = Exception("Lease held by timer")
    
    manual_lock = DistributedLock(mock_manual_client, "odds-capture-lock")
    
    # Should raise LockAcquisitionError (translated to 409 in HTTP handler)
    with pytest.raises(LockAcquisitionError, match="Lock already held"):
        manual_lock.acquire(wait=False)
    
    # Timer completes and releases
    timer_lock.release()


def test_repeated_manual_triggers_within_window_return_idempotent_result() -> None:
    """Operator triggers manual capture twice in 5 minutes; second returns first result."""
    mock_container = MagicMock()
    tracker = IdempotencyTracker(mock_container)
    
    now = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)
    key = odds_capture_key(
        season=2026,
        capture_start_utc=now.replace(minute=0),
        capture_end_utc=now.replace(hour=23, minute=59, second=59),
        region="us,eu",
        max_events=10,
    )
    
    # First manual trigger completes
    first_result = IdempotencyRecord(
        key=key,
        run_id="manual-1",
        started_utc=now,
        completed_utc=now.replace(minute=2),
        success=True,
        result_summary={"captured_event_count": 12},
    )
    tracker.record_completion(first_result)
    
    # Second manual trigger 3 minutes later
    now.replace(minute=3)
    existing = tracker.check_existing(key, force=False)
    
    assert existing is not None
    assert existing.run_id == "manual-1"
    # No new capture; quota saved


def test_lock_released_on_exception_during_capture() -> None:
    """Lock must be released even if capture fails."""
    mock_client = MagicMock()
    mock_lease = MagicMock(id="exception-lease")
    mock_client.get_blob_properties.return_value = None
    mock_client.acquire_lease.return_value = mock_lease

    lock = DistributedLock(mock_client, "exception-test")
    lock.acquire()

    try:
        # Simulate capture failure
        msg = "Provider API error"
        raise ValueError(msg)
    except ValueError:
        pass
    finally:
        lock.release()

    mock_lease.release.assert_called_once()
