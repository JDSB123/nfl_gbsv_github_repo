"""Distributed locks using Azure Blob Storage leases for exclusive execution."""

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

if TYPE_CHECKING:
    from azure.storage.blob import BlobClient, BlobLeaseClient

logger = logging.getLogger(__name__)


class LockAcquisitionError(Exception):
    """Raised when a distributed lock cannot be acquired."""

    pass


class DistributedLock:
    """Azure Blob lease-based distributed lock for exclusive execution.
    
    Prevents duplicate concurrent runs across multiple instances/triggers.
    Uses Azure Blob Storage's native lease mechanism for atomicity.
    
    Example:
        with DistributedLock(blob_client, "odds-capture-2026-10-11", duration=60):
            # Only one process can execute this block at a time
            capture_odds()
    """

    def __init__(
        self,
        blob_client: "BlobClient",
        lock_scope: str,
        duration_seconds: int = 60,
        create_if_missing: bool = True,
    ):
        """Initialize distributed lock.
        
        Args:
            blob_client: Azure BlobClient for the lock blob
            lock_scope: Unique identifier for the lock scope
            duration_seconds: Lease duration (15-60 seconds, auto-renewed)
            create_if_missing: Create lock blob if it doesn't exist
        """
        self.blob_client = blob_client
        self.lock_scope = lock_scope
        self.duration = max(15, min(60, duration_seconds))
        self.create_if_missing = create_if_missing
        self.lease_client: "BlobLeaseClient | None" = None
        self._acquired = False

    def _ensure_blob_exists(self) -> None:
        """Create lock blob if it doesn't exist."""
        if not self.create_if_missing:
            return
        
        try:
            # Check if blob exists
            self.blob_client.get_blob_properties()
        except ResourceNotFoundError:
            # Create empty blob as lock marker
            lock_metadata = {
                "lock_scope": self.lock_scope,
                "created_utc": datetime.now(UTC).isoformat(),
                "purpose": "distributed_lock",
            }
            try:
                self.blob_client.upload_blob(
                    b"",
                    metadata=lock_metadata,
                    overwrite=False,
                )
                logger.info(
                    "Created lock blob: scope=%s, blob=%s",
                    self.lock_scope,
                    self.blob_client.blob_name,
                )
            except ResourceExistsError:
                # Another process created it concurrently; this is fine
                pass

    def acquire(self, wait: bool = False, wait_timeout_seconds: int = 10) -> bool:
        """Attempt to acquire the distributed lock.
        
        Args:
            wait: If True, retry acquisition for up to wait_timeout_seconds
            wait_timeout_seconds: Maximum time to wait if wait=True
            
        Returns:
            True if lock acquired, False otherwise
            
        Raises:
            LockAcquisitionError: If lock cannot be acquired and wait=False
        """
        self._ensure_blob_exists()
        
        start = datetime.now(UTC)
        deadline = start + timedelta(seconds=wait_timeout_seconds)
        attempt = 0
        
        while True:
            attempt += 1
            try:
                self.lease_client = self.blob_client.acquire_lease(self.duration)
                self._acquired = True
                logger.info(
                    "Acquired lock: scope=%s, blob=%s, lease_id=%s, attempt=%d",
                    self.lock_scope,
                    self.blob_client.blob_name,
                    self.lease_client.id[:8],
                    attempt,
                )
                return True
            except ResourceNotFoundError as err:
                # Blob deleted between existence check and lease; recreate
                self._ensure_blob_exists()
                if not wait or datetime.now(UTC) >= deadline:
                    raise LockAcquisitionError(
                        f"Lock blob deleted: scope={self.lock_scope}, "
                        f"blob={self.blob_client.blob_name}"
                    ) from err
            except Exception as error:
                # Lease already held by another process
                if not wait or datetime.now(UTC) >= deadline:
                    raise LockAcquisitionError(
                        f"Lock already held: scope={self.lock_scope}, "
                        f"blob={self.blob_client.blob_name}, "
                        f"error={type(error).__name__}: {error}"
                    ) from error
                # Wait and retry
                import time

                time.sleep(min(1.0, (deadline - datetime.now(UTC)).total_seconds()))

    def release(self) -> None:
        """Release the distributed lock."""
        if not self._acquired or self.lease_client is None:
            return
        
        try:
            self.lease_client.release()
            logger.info(
                "Released lock: scope=%s, blob=%s",
                self.lock_scope,
                self.blob_client.blob_name,
            )
        except Exception as error:
            logger.warning(
                "Failed to release lock: scope=%s, blob=%s, error=%s",
                self.lock_scope,
                self.blob_client.blob_name,
                error,
            )
        finally:
            self._acquired = False
            self.lease_client = None

    def __enter__(self) -> "DistributedLock":
        """Context manager entry: acquire lock."""
        self.acquire(wait=False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
        """Context manager exit: release lock."""
        self.release()


@contextmanager
def distributed_lock(
    blob_client: "BlobClient",
    lock_scope: str,
    duration_seconds: int = 60,
    wait: bool = False,
    wait_timeout_seconds: int = 10,
) -> Iterator[None]:
    """Context manager for distributed lock acquisition.
    
    Args:
        blob_client: Azure BlobClient for the lock blob
        lock_scope: Unique identifier for the lock scope
        duration_seconds: Lease duration (15-60 seconds)
        wait: If True, wait up to wait_timeout_seconds for lock
        wait_timeout_seconds: Maximum wait time if wait=True
        
    Yields:
        None (lock held for duration of context)
        
    Raises:
        LockAcquisitionError: If lock cannot be acquired
        
    Example:
        with distributed_lock(blob_client, "weekly-pipeline", wait=True):
            run_weekly_pipeline()
    """
    lock = DistributedLock(blob_client, lock_scope, duration_seconds)
    lock.acquire(wait=wait, wait_timeout_seconds=wait_timeout_seconds)
    try:
        yield
    finally:
        lock.release()


def lock_scope_key(scope: str, *components: str) -> str:
    """Generate a deterministic lock scope key from components.
    
    Args:
        scope: Base scope (e.g., "odds-capture", "model-pipeline")
        components: Additional scope components (season, date, slate, etc.)
        
    Returns:
        Deterministic lock scope key
        
    Example:
        >>> lock_scope_key("odds", "2026", "2026-10-11")
        'odds:2026:2026-10-11'
    """
    parts = [scope, *list(components)]
    return ":".join(str(p) for p in parts)


def lock_blob_name(scope: str) -> str:
    """Generate a valid blob name for a lock scope.
    
    Args:
        scope: Lock scope key from lock_scope_key()
        
    Returns:
        Valid blob name for Azure Storage
        
    Example:
        >>> lock_blob_name("odds:2026:2026-10-11")
        'locks/odds-2026-2026-10-11.lock'
    """
    # Use hash for very long scope keys
    if len(scope) > 200:
        scope_hash = hashlib.sha256(scope.encode()).hexdigest()[:16]
        scope = f"{scope[:180]}:{scope_hash}"
    
    # Replace colons with hyphens for blob name safety
    safe_scope = scope.replace(":", "-").replace("/", "-")
    return f"locks/{safe_scope}.lock"
