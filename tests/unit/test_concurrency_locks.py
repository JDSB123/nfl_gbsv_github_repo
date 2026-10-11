"""Tests for distributed locks using Azure Blob Storage leases."""

from unittest.mock import MagicMock, patch

import pytest
from azure.core.exceptions import ResourceNotFoundError

from gbsv_nfl.concurrency.locks import (
    DistributedLock,
    LockAcquisitionError,
    distributed_lock,
    lock_blob_name,
    lock_scope_key,
)


def test_lock_scope_key_joins_components() -> None:
    assert lock_scope_key("odds", "2026", "2026-10-11") == "odds:2026:2026-10-11"
    assert lock_scope_key("pipeline") == "pipeline"


def test_lock_blob_name_generates_valid_path() -> None:
    assert lock_blob_name("odds:2026:2026-10-11") == "locks/odds-2026-2026-10-11.lock"
    assert lock_blob_name("pipeline") == "locks/pipeline.lock"


def test_lock_blob_name_handles_long_scope() -> None:
    long_scope = "x" * 250
    blob_name = lock_blob_name(long_scope)
    assert blob_name.startswith("locks/")
    assert blob_name.endswith(".lock")
    assert len(blob_name) < 256  # Azure blob name limit


def test_distributed_lock_creates_blob_if_missing() -> None:
    mock_client = MagicMock()
    # First call raises (blob doesn't exist), subsequent calls return props (after creation)
    mock_props = MagicMock()
    mock_props.metadata = {}
    mock_client.get_blob_properties.side_effect = [
        ResourceNotFoundError(),
        mock_props,
    ]
    mock_client.upload_blob.return_value = None
    mock_lease = MagicMock(id="lease-id-123")
    mock_client.acquire_lease.return_value = mock_lease
    
    lock = DistributedLock(mock_client, "test-scope", create_if_missing=True)
    lock.acquire()
    
    # get_blob_properties called once in _ensure_blob_exists, once in _update_heartbeat
    assert mock_client.get_blob_properties.call_count >= 1
    mock_client.upload_blob.assert_called_once()
    mock_client.acquire_lease.assert_called_once()


def test_distributed_lock_skips_blob_creation_when_disabled() -> None:
    mock_client = MagicMock()
    mock_props = MagicMock()
    mock_props.metadata = {}
    mock_client.get_blob_properties.return_value = mock_props
    mock_lease = MagicMock(id="lease-id-123")
    mock_client.acquire_lease.return_value = mock_lease
    
    lock = DistributedLock(mock_client, "test-scope", create_if_missing=False)
    lock.acquire()
    
    # Blob creation skipped, but heartbeat update calls get_blob_properties
    mock_client.upload_blob.assert_not_called()
    mock_client.acquire_lease.assert_called_once()


def test_distributed_lock_raises_on_acquisition_failure() -> None:
    mock_client = MagicMock()
    mock_client.get_blob_properties.return_value = None
    mock_client.acquire_lease.side_effect = Exception("Lease already held")
    
    lock = DistributedLock(mock_client, "test-scope")
    
    with pytest.raises(LockAcquisitionError, match="Lock already held"):
        lock.acquire(wait=False)


def test_distributed_lock_waits_and_retries_when_requested() -> None:
    mock_client = MagicMock()
    mock_client.get_blob_properties.return_value = None
    mock_client.acquire_lease.side_effect = [
        Exception("Lease held"),
        Exception("Lease held"),
        MagicMock(id="lease-id-456"),
    ]
    
    lock = DistributedLock(mock_client, "test-scope")
    
    with patch("time.sleep"):
        result = lock.acquire(wait=True, wait_timeout_seconds=10)
    
    assert result is True
    assert mock_client.acquire_lease.call_count == 3


def test_distributed_lock_releases_lease() -> None:
    mock_client = MagicMock()
    mock_lease = MagicMock(id="lease-id-789")
    mock_client.acquire_lease.return_value = mock_lease
    mock_client.get_blob_properties.return_value = None
    
    lock = DistributedLock(mock_client, "test-scope")
    lock.acquire()
    lock.release()
    
    mock_lease.release.assert_called_once()


def test_distributed_lock_context_manager() -> None:
    mock_client = MagicMock()
    mock_lease = MagicMock(id="lease-id-ctx")
    mock_client.acquire_lease.return_value = mock_lease
    mock_client.get_blob_properties.return_value = None
    
    with DistributedLock(mock_client, "ctx-scope") as lock:
        assert lock._acquired is True
    
    mock_lease.release.assert_called_once()


def test_distributed_lock_context_manager_releases_on_exception() -> None:
    mock_client = MagicMock()
    mock_lease = MagicMock(id="lease-id-exc")
    mock_client.acquire_lease.return_value = mock_lease
    mock_client.get_blob_properties.return_value = None

    with pytest.raises(ValueError), DistributedLock(mock_client, "exc-scope"):
        msg = "Test error"
        raise ValueError(msg)

    mock_lease.release.assert_called_once()


def test_distributed_lock_helper() -> None:
    mock_client = MagicMock()
    mock_lease = MagicMock(id="lease-id-helper")
    mock_client.acquire_lease.return_value = mock_lease
    mock_client.get_blob_properties.return_value = None
    
    with distributed_lock(mock_client, "helper-scope", duration_seconds=45):
        pass
    
    mock_client.acquire_lease.assert_called_once_with(45)
    mock_lease.release.assert_called_once()


def test_concurrent_lock_acquisition_blocks_second_caller() -> None:
    """Simulate two processes competing for the same lock."""
    mock_client_1 = MagicMock()
    mock_client_2 = MagicMock()
    
    mock_lease_1 = MagicMock(id="lease-process-1")
    mock_client_1.get_blob_properties.return_value = None
    mock_client_1.acquire_lease.return_value = mock_lease_1
    
    # Second process sees lease already held
    mock_client_2.get_blob_properties.return_value = None
    mock_client_2.acquire_lease.side_effect = Exception("Lease is already present")
    
    # First process acquires successfully
    lock_1 = DistributedLock(mock_client_1, "concurrent-test")
    lock_1.acquire()
    
    # Second process fails
    lock_2 = DistributedLock(mock_client_2, "concurrent-test")
    with pytest.raises(LockAcquisitionError, match="Lock already held"):
        lock_2.acquire(wait=False)
    
    # First process releases
    lock_1.release()
    
    # Now second process could acquire (if lease expired)
    mock_client_2.acquire_lease.side_effect = None
    mock_lease_2 = MagicMock(id="lease-process-2")
    mock_client_2.acquire_lease.return_value = mock_lease_2
    
    lock_2_retry = DistributedLock(mock_client_2, "concurrent-test")
    lock_2_retry.acquire()
    assert lock_2_retry._acquired is True


def test_lock_release_handles_missing_lease_gracefully() -> None:
    """Release should not raise if lease client is None."""
    mock_client = MagicMock()
    lock = DistributedLock(mock_client, "test-scope")
    
    # Never acquired
    lock.release()  # Should not raise
    
    assert lock._acquired is False
