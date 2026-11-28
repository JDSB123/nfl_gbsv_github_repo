"""Blob sync for the historical backfill store, isolated from the live odds store.

The backfill writes only ``silver/historical_odds_observations.sqlite3``. Exclusive
access is held through a 60 s blob lease on a sibling lock blob that a background
thread renews; uploads are ETag-conditional so a concurrent writer is detected
instead of silently overwritten.

The store reaches several GB, so it is streamed to and from disk; it is never held
in memory as one ``bytes`` object. A sidecar ``.etag`` file records which blob
version the local file descends from, so a resume skips the download when the local
file already matches the blob (same size and ETag).
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Protocol

from gbsv_nfl.concurrency.locks import DistributedLock

logger = logging.getLogger(__name__)

HISTORICAL_STORE_BLOB = "silver/historical_odds_observations.sqlite3"
HISTORICAL_LOCK_BLOB = "silver/historical_odds_observations.lock"
# The live store the scheduled capture/pipeline reads and writes. The backfill must
# never download or upload it.
LIVE_STORE_BLOB = "silver/odds_observations.sqlite3"

LEASE_SECONDS = 60
RENEW_INTERVAL_SECONDS = 20.0
# Parallel block transfers; each worker buffers one chunk (a few MiB), not the file.
TRANSFER_MAX_CONCURRENCY = 4


class HistoricalStoreSyncError(RuntimeError):
    """Historical store could not be synced safely."""


class HistoricalStoreConflictError(HistoricalStoreSyncError):
    """The blob changed under us (ETag / existence precondition failed)."""


class BlobClientProvider(Protocol):
    def get_blob_client(self, blob_name: str) -> Any: ...


class _LeaseRenewer:
    """Renew a lease on a fixed interval from a daemon thread.

    ``DistributedLock`` also renews in its own thread but only logs failures; this
    renewer (renewing the same lease is idempotent) records the failure so
    ``sync()`` can refuse to write once exclusivity is lost.
    """

    def __init__(self, lock: DistributedLock, interval_seconds: float) -> None:
        self._lock = lock
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="historical-lease-renewer", daemon=True
        )
        self.renewals = 0
        self.error: Exception | None = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=self._interval + 5)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            lease = self._lock.lease_client
            if lease is None:
                return
            try:
                lease.renew()
                self.renewals += 1
            except Exception as error:  # lease lost: stop renewing, surface on next sync
                logger.error("historical store lease renewal failed: %s", error)
                self.error = error
                return


class HistoricalStoreBlobSync:
    """Lock, download, and conditionally upload the historical observation store."""

    def __init__(
        self,
        container: BlobClientProvider,
        local_path: Path,
        *,
        lease_seconds: int = LEASE_SECONDS,
        renew_interval_seconds: float = RENEW_INTERVAL_SECONDS,
        lock_wait_seconds: int = 30,
    ) -> None:
        if local_path.name == Path(LIVE_STORE_BLOB).name:
            raise ValueError("historical sync must not target the live odds store")
        self._container = container
        self.local_path = local_path
        self._lease_seconds = lease_seconds
        self._renew_interval = renew_interval_seconds
        self._lock_wait = lock_wait_seconds
        self._lock: DistributedLock | None = None
        self._renewer: _LeaseRenewer | None = None
        self.etag: str | None = None

    def open(self) -> bool:
        """Acquire the lease, start renewing it, then download. True if blob existed."""
        from azure.core.exceptions import ResourceNotFoundError

        lock = DistributedLock(
            self._container.get_blob_client(HISTORICAL_LOCK_BLOB),
            "historical-backfill",
            duration_seconds=self._lease_seconds,
        )
        lock.acquire(wait=True, wait_timeout_seconds=self._lock_wait)
        self._lock = lock
        self._renewer = _LeaseRenewer(lock, self._renew_interval)
        self._renewer.start()

        client = self._container.get_blob_client(HISTORICAL_STORE_BLOB)
        try:
            properties = client.get_blob_properties()
        except ResourceNotFoundError:
            self.etag = None
            return False
        remote_etag = str(properties.etag)
        if self._local_matches(remote_etag, int(properties.size)):
            logger.info("local historical store matches blob %s; skipping download", remote_etag)
            self.etag = remote_etag
            return True

        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        self._etag_path.unlink(missing_ok=True)
        partial = self.local_path.with_name(self.local_path.name + ".download")
        try:
            downloader = client.download_blob(max_concurrency=TRANSFER_MAX_CONCURRENCY)
            with partial.open("wb") as handle:
                downloader.readinto(handle)
        except ResourceNotFoundError:
            partial.unlink(missing_ok=True)
            self.etag = None
            return False
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        # ETag comes from the same response as the bytes: no read/properties race.
        self.etag = str(downloader.properties.etag)
        os.replace(partial, self.local_path)
        self._write_etag_marker()
        return True

    @property
    def _etag_path(self) -> Path:
        return self.local_path.with_name(self.local_path.name + ".etag")

    def _local_matches(self, remote_etag: str, remote_size: int) -> bool:
        try:
            local_size = self.local_path.stat().st_size
            local_etag = self._etag_path.read_text(encoding="utf-8").strip()
        except OSError:
            return False
        return local_size == remote_size and local_etag == remote_etag

    def _write_etag_marker(self) -> None:
        if self.etag is not None:
            self._etag_path.write_text(self.etag, encoding="utf-8")

    def sync(self) -> int:
        """Upload the local store; only if the blob is unchanged since our last read/write."""
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

        if self._lock is None:
            raise HistoricalStoreSyncError("historical store sync used before open()")
        if self._renewer is not None and self._renewer.error is not None:
            raise HistoricalStoreSyncError(
                f"lost historical store lease: {self._renewer.error}"
            ) from self._renewer.error
        size = self.local_path.stat().st_size
        client = self._container.get_blob_client(HISTORICAL_STORE_BLOB)
        try:
            with self.local_path.open("rb") as handle:
                if self.etag is not None:
                    result = client.upload_blob(
                        handle,
                        length=size,
                        overwrite=True,
                        etag=self.etag,
                        match_condition=MatchConditions.IfNotModified,
                        max_concurrency=TRANSFER_MAX_CONCURRENCY,
                    )
                else:
                    # First write: create only if nobody else created it meanwhile.
                    result = client.upload_blob(
                        handle,
                        length=size,
                        overwrite=False,
                        max_concurrency=TRANSFER_MAX_CONCURRENCY,
                    )
        except (ResourceModifiedError, ResourceExistsError) as error:
            raise HistoricalStoreConflictError(
                "historical store blob changed concurrently; refusing to overwrite"
            ) from error
        etag = result.get("etag") if isinstance(result, dict) else None
        self.etag = str(etag) if etag else str(client.get_blob_properties().etag)
        self._write_etag_marker()
        return size

    def close(self) -> None:
        if self._renewer is not None:
            self._renewer.stop()
            self._renewer = None
        if self._lock is not None:
            self._lock.release()
            self._lock = None
