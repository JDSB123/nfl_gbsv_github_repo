"""Distributed locks using Azure Blob Storage leases for exclusive execution."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

if TYPE_CHECKING:
    from azure.storage.blob import BlobClient, BlobLeaseClient
else:
    BlobClient = object
    BlobLeaseClient = object

logger = logging.getLogger(__name__)

# Stale lock detection: break locks with heartbeat older than this threshold
STALE_LOCK_THRESHOLD_SECONDS = 300  # 5 minutes


class LockAcquisitionError(Exception):
    """Raised when a distributed lock cannot be acquired."""

    pass


class DistributedLock:
    """Azure Blob lease-based distributed lock for exclusive execution.
    
    Prevents duplicate concurrent runs across multiple instances/triggers.
    Uses Azure Blob Storage's native lease mechanism for atomicity.
    
    Supports infinite leases with guaranteed release in finally block.
    
    Example:
        with DistributedLock(blob_client, "odds-capture-2026-10-11", duration=-1):
            # Only one process can execute this block at a time
            # Lease is held indefinitely until released in finally
            capture_odds()
    """

    def __init__(
        self,
        blob_client: BlobClient,
        lock_scope: str,
        duration_seconds: int = 60,
        create_if_missing: bool = True,
    ):
        """Initialize distributed lock.
        
        Args:
            blob_client: Azure BlobClient for the lock blob
            lock_scope: Unique identifier for the lock scope
            duration_seconds: Lease duration in seconds (15-60), or -1 for infinite
            create_if_missing: Create lock blob if it doesn't exist
        """
        self.blob_client = blob_client
        self.lock_scope = lock_scope
        # Azure supports 15-60 seconds or -1 (infinite)
        if duration_seconds == -1:
            self.duration = -1
        else:
            self.duration = max(15, min(60, duration_seconds))
        self.create_if_missing = create_if_missing
        self.lease_client: BlobLeaseClient | None = None
        self._acquired = False
        self._renew_thread: Any = None
        self._stop_renew = False

    def _ensure_blob_exists(self) -> None:
        """Create lock blob if it doesn't exist."""
        if not self.create_if_missing:
            return
        
        try:
            # Check if blob exists
            self.blob_client.get_blob_properties()
        except ResourceNotFoundError:
            # Create empty blob as lock marker with heartbeat metadata
            import socket
            
            lock_metadata = {
                "lock_scope": self.lock_scope,
                "created_utc": datetime.now(UTC).isoformat(),
                "purpose": "distributed_lock",
                "owner": socket.gethostname(),
                "heartbeat_utc": datetime.now(UTC).isoformat(),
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
    
    def _check_and_break_stale_lock(self) -> bool:
        """Check if lock is stale and break it if so.
        
        Returns:
            True if lock was broken, False otherwise
        """
        try:
            props = self.blob_client.get_blob_properties()
            metadata = props.metadata or {}
            
            heartbeat_str = metadata.get("heartbeat_utc")
            if not heartbeat_str:
                # No heartbeat metadata; can't determine staleness
                return False
            
            try:
                heartbeat = datetime.fromisoformat(heartbeat_str.replace("Z", "+00:00"))
                now = datetime.now(UTC)
                age_seconds = (now - heartbeat).total_seconds()
                
                if age_seconds > STALE_LOCK_THRESHOLD_SECONDS:
                    owner = metadata.get("owner", "unknown")
                    logger.warning(
                        "Stale lock detected: scope=%s, owner=%s, age=%.0fs; breaking lease",
                        self.lock_scope,
                        owner,
                        age_seconds,
                    )
                    
                    # Break the lease (requires a new lease client with no lease_id)
                    try:
                        from azure.storage.blob import BlobLeaseClient
                        
                        break_lease_client = BlobLeaseClient(self.blob_client)
                        break_lease_client.break_lease()
                        logger.info("Broke stale lock: scope=%s", self.lock_scope)
                        return True
                    except Exception as break_error:
                        logger.warning(
                            "Failed to break stale lock: %s",
                            break_error,
                        )
                        return False
            except (ValueError, TypeError) as parse_error:
                logger.warning(
                    "Failed to parse heartbeat timestamp: %s",
                    parse_error,
                )
                return False
        except Exception as check_error:
            logger.debug(
                "Could not check for stale lock: %s",
                check_error,
            )
            return False
        
        return False
    
    def _update_heartbeat(self) -> None:
        """Update heartbeat metadata on lock blob."""
        if not self._acquired:
            return
        
        try:
            import socket
            
            props = self.blob_client.get_blob_properties()
            metadata = props.metadata or {}
            metadata["heartbeat_utc"] = datetime.now(UTC).isoformat()
            metadata["owner"] = socket.gethostname()
            
            self.blob_client.set_blob_metadata(metadata, lease=self.lease_client)
        except Exception as error:
            logger.warning(
                "Failed to update heartbeat: %s",
                error,
            )
    
    def _renew_lease_loop(self) -> None:
        """Background thread to renew lease and update heartbeat."""
        while not self._stop_renew and self._acquired:
            time.sleep(self.duration // 2)  # Renew at half the lease duration
            
            if self._stop_renew or not self._acquired:
                break
            
            try:
                if self.lease_client:
                    self.lease_client.renew()
                    self._update_heartbeat()
                    logger.debug(
                        "Renewed lease: scope=%s, lease_id=%s",
                        self.lock_scope,
                        self.lease_client.id[:8] if self.lease_client.id else "none",
                    )
            except Exception as error:
                logger.error(
                    "Failed to renew lease: scope=%s, error=%s",
                    self.lock_scope,
                    error,
                )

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
                
                # Update heartbeat immediately after acquisition
                self._update_heartbeat()
                
                # Start background renewal thread
                self._stop_renew = False
                self._renew_thread = threading.Thread(
                    target=self._renew_lease_loop,
                    daemon=True,
                    name=f"lease-renew-{self.lock_scope}",
                )
                self._renew_thread.start()
                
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
                # Lease already held by another process; check if stale
                if attempt == 1 and self._check_and_break_stale_lock():
                    # Stale lock was broken; retry immediately
                    continue
                
                if not wait or datetime.now(UTC) >= deadline:
                    raise LockAcquisitionError(
                        f"Lock already held: scope={self.lock_scope}, "
                        f"blob={self.blob_client.blob_name}, "
                        f"error={type(error).__name__}: {error}"
                    ) from error
                # Wait and retry
                time.sleep(min(1.0, (deadline - datetime.now(UTC)).total_seconds()))

    def release(self) -> None:
        """Release the distributed lock and stop renewal thread."""
        if not self._acquired or self.lease_client is None:
            return
        
        # Stop renewal thread first
        self._stop_renew = True
        if self._renew_thread and self._renew_thread.is_alive():
            self._renew_thread.join(timeout=2.0)
        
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
            self._renew_thread = None

    def __enter__(self) -> DistributedLock:
        """Context manager entry: acquire lock."""
        self.acquire(wait=False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
        """Context manager exit: release lock."""
        self.release()


@contextmanager
def distributed_lock(
    blob_client: BlobClient,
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
