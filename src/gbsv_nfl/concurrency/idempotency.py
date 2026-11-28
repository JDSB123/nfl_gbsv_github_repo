"""Idempotency tracking for odds capture and pipeline runs."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from azure.core.exceptions import ResourceNotFoundError

from gbsv_nfl.logging_redact import redact_any

logger = logging.getLogger(__name__)


class BlobClientProtocol(Protocol):
    """Protocol for blob client returned by get_blob_client."""

    def download_blob(self) -> Any: ...

    def upload_blob(
        self, data: bytes, *, overwrite: bool = True, metadata: dict[str, str] | None = None
    ) -> None: ...


class BlobContainerProtocol(Protocol):
    """Protocol for blob container with get_blob_client support."""

    def get_blob_client(self, blob_name: str) -> BlobClientProtocol: ...


@dataclass(frozen=True, slots=True)
class IdempotencyKey:
    """Unique key identifying an operation that should run exactly once."""

    operation: str  # "odds-capture", "model-pipeline", "board-run"
    scope: str  # Season, date range, or other scope
    window_start_utc: datetime
    window_end_utc: datetime
    parameters_hash: str  # Hash of operation parameters

    def to_string(self) -> str:
        """Convert to deterministic string representation."""
        return (
            f"{self.operation}:"
            f"{self.scope}:"
            f"{self.window_start_utc.isoformat()}:"
            f"{self.window_end_utc.isoformat()}:"
            f"{self.parameters_hash}"
        )

    def blob_name(self) -> str:
        """Generate blob name for idempotency tracking."""
        # Use hash for blob name to ensure valid length/characters
        key_str = self.to_string()
        key_hash = hashlib.sha256(key_str.encode()).hexdigest()[:32]
        date_prefix = self.window_start_utc.strftime("%Y-%m-%d")
        return f"idempotency/{self.operation}/{date_prefix}/{key_hash}.json"


@dataclass(frozen=True, slots=True)
class IdempotencyRecord:
    """Computation result, with a separate publication receipt when required."""

    key: IdempotencyKey
    run_id: str
    started_utc: datetime
    completed_utc: datetime
    success: bool
    result_summary: dict[str, Any]
    error: str | None = None
    publication: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "key": {
                "operation": self.key.operation,
                "scope": self.key.scope,
                "window_start_utc": self.key.window_start_utc.isoformat(),
                "window_end_utc": self.key.window_end_utc.isoformat(),
                "parameters_hash": self.key.parameters_hash,
            },
            "run_id": self.run_id,
            "started_utc": self.started_utc.isoformat(),
            "completed_utc": self.completed_utc.isoformat(),
            "success": self.success,
            "result_summary": redact_any(self.result_summary),
            "error": redact_any(self.error),
            "publication": redact_any(self.publication),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IdempotencyRecord:
        """Load from dictionary."""
        key_data = data["key"]
        key = IdempotencyKey(
            operation=key_data["operation"],
            scope=key_data["scope"],
            window_start_utc=datetime.fromisoformat(key_data["window_start_utc"]),
            window_end_utc=datetime.fromisoformat(key_data["window_end_utc"]),
            parameters_hash=key_data["parameters_hash"],
        )
        return cls(
            key=key,
            run_id=data["run_id"],
            started_utc=datetime.fromisoformat(data["started_utc"]),
            completed_utc=datetime.fromisoformat(data["completed_utc"]),
            success=data["success"],
            result_summary=data["result_summary"],
            error=data.get("error"),
            publication=data.get("publication")
            if isinstance(data.get("publication"), dict)
            else None,
        )


class IdempotencyTracker:
    """Track and enforce idempotent operations using Azure Blob Storage."""

    def __init__(
        self, container_client: BlobContainerProtocol | None, data_dir: Path | None = None
    ):
        """Initialize idempotency tracker.

        Args:
            container_client: Blob container with get_blob_client support.
                             Can be AzureBlobContainer wrapper or raw ContainerClient.
                             If None, tracking is disabled (local dev).
            data_dir: Base directory for local fallback cache. Defaults to current directory.
        """
        self.container = container_client
        self.data_dir = data_dir or Path(".")
        self._local_cache: dict[str, IdempotencyRecord] = {}

    def _local_fallback_path(self, key: IdempotencyKey) -> Path:
        """Generate local filesystem path when blob storage unavailable."""
        return self.data_dir / ".idempotency-cache" / key.blob_name()

    def check_existing(
        self, key: IdempotencyKey, *, force: bool = False
    ) -> IdempotencyRecord | None:
        """Check if operation already completed successfully with this key.

        Args:
            key: Idempotency key for the operation
            force: If True, ignore existing records (explicit override)

        Returns:
            Successful record if found and not forced, None otherwise.
            Failed attempts remain persisted for diagnostics but permit retry.
            Multi-stage callers must additionally check the publication receipt;
            successful computation does not establish a successful upload.
        """
        if force:
            logger.info(
                "Idempotency check bypassed: operation=%s, scope=%s, force=True",
                key.operation,
                key.scope,
            )
            return None

        # Check local cache first
        cache_key = key.to_string()
        if cache_key in self._local_cache:
            record = self._local_cache[cache_key]
            logger.info(
                "Idempotency hit (cache): operation=%s, run_id=%s",
                key.operation,
                record.run_id,
            )
            return record if record.success else None

        # Check blob storage
        if self.container is not None:
            blob_name = key.blob_name()
            blob_client = self.container.get_blob_client(blob_name)
            try:
                data = blob_client.download_blob().readall()
                record = IdempotencyRecord.from_dict(json.loads(data))
                self._local_cache[cache_key] = record
                logger.info(
                    "Idempotency hit (blob): operation=%s, run_id=%s, blob=%s",
                    key.operation,
                    record.run_id,
                    blob_name,
                )
                return record if record.success else None
            except ResourceNotFoundError:
                pass
            except Exception as error:
                logger.warning(
                    "Failed to check idempotency record: blob=%s, error=%s",
                    blob_name,
                    error,
                )

        # Check local filesystem fallback
        local_path = self._local_fallback_path(key)
        if local_path.exists():
            try:
                with open(local_path, encoding="utf-8") as f:
                    record = IdempotencyRecord.from_dict(json.load(f))
                self._local_cache[cache_key] = record
                logger.info(
                    "Idempotency hit (local): operation=%s, run_id=%s",
                    key.operation,
                    record.run_id,
                )
                return record if record.success else None
            except Exception as error:
                logger.warning(
                    "Failed to read local idempotency record: path=%s, error=%s",
                    local_path,
                    error,
                )

        logger.info(
            "Idempotency miss: operation=%s, scope=%s, window=%s to %s",
            key.operation,
            key.scope,
            key.window_start_utc.isoformat(),
            key.window_end_utc.isoformat(),
        )
        return None

    def record_completion(self, record: IdempotencyRecord) -> None:
        """Record an attempt; only successful completion suppresses later execution.

        Args:
            record: Idempotency record to persist
        """
        cache_key = record.key.to_string()
        self._local_cache[cache_key] = record

        data_bytes = json.dumps(record.to_dict(), indent=2).encode("utf-8")

        # Write to blob storage
        if self.container is not None:
            blob_name = record.key.blob_name()
            try:
                blob_client = self.container.get_blob_client(blob_name)
                blob_client.upload_blob(
                    data_bytes,
                    overwrite=True,
                    metadata={
                        "operation": record.key.operation,
                        "run_id": record.run_id,
                        "success": str(record.success).lower(),
                        "completed_utc": record.completed_utc.isoformat(),
                    },
                )
                logger.info(
                    "Recorded idempotency: operation=%s, run_id=%s, blob=%s",
                    record.key.operation,
                    record.run_id,
                    blob_name,
                )
            except Exception as error:
                logger.warning(
                    "Failed to write idempotency record to blob: blob=%s, error=%s",
                    blob_name,
                    error,
                )

        # Write local fallback
        local_path = self._local_fallback_path(record.key)
        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with open(local_path, "w", encoding="utf-8") as f:
                f.write(data_bytes.decode("utf-8"))
            logger.debug(
                "Wrote local idempotency record: operation=%s, path=%s",
                record.key.operation,
                local_path,
            )
        except Exception as error:
            logger.warning(
                "Failed to write local idempotency record: path=%s, error=%s",
                local_path,
                error,
            )


def compute_parameters_hash(params: dict[str, Any]) -> str:
    """Compute deterministic hash of operation parameters.

    Args:
        params: Operation parameters dictionary

    Returns:
        SHA256 hash of canonical JSON representation
    """
    canonical = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def odds_capture_key(
    season: int,
    capture_start_utc: datetime,
    capture_end_utc: datetime,
    region: str,
    max_events: int,
) -> IdempotencyKey:
    """Generate idempotency key for odds capture operation.

    Args:
        season: NFL season
        capture_start_utc: Start of capture window
        capture_end_utc: End of capture window
        region: Odds API region(s)
        max_events: Maximum events to capture

    Returns:
        Idempotency key for this odds capture
    """
    params = {
        "region": region,
        "max_events": max_events,
    }
    return IdempotencyKey(
        operation="odds-capture",
        scope=str(season),
        window_start_utc=capture_start_utc,
        window_end_utc=capture_end_utc,
        parameters_hash=compute_parameters_hash(params),
    )


def model_pipeline_key(
    season: int,
    run_date: datetime,
    window_key: str,
    train_min_season: int,
    weather_limit: int,
) -> IdempotencyKey:
    """Generate idempotency key for model pipeline run.

    Args:
        season: Target season
        run_date: Date of pipeline run
        window_key: Unique window identifier to distinguish multiple runs in same day
        train_min_season: Minimum training season
        weather_limit: Weather fetch limit

    Returns:
        Idempotency key for this pipeline run
    """
    window_start = run_date.replace(hour=0, minute=0, second=0, microsecond=0)
    window_end = window_start + timedelta(days=1)
    params = {
        "window_key": window_key,
        "train_min_season": train_min_season,
        "weather_limit": weather_limit,
    }
    return IdempotencyKey(
        operation="model-pipeline",
        scope=str(season),
        window_start_utc=window_start,
        window_end_utc=window_end,
        parameters_hash=compute_parameters_hash(params),
    )


def board_run_key(season: int, run_time: datetime, capture_limit: int) -> IdempotencyKey:
    """Generate idempotency key for board/prediction run.

    Args:
        season: NFL season
        run_time: Time of board run
        capture_limit: Odds capture limit

    Returns:
        Idempotency key for this board run
    """
    # Board runs are idempotent within 5-minute windows
    window_start = run_time.replace(second=0, microsecond=0)
    window_start = window_start.replace(minute=(window_start.minute // 5) * 5)
    window_end = window_start + timedelta(minutes=5)

    params = {"capture_limit": capture_limit}
    return IdempotencyKey(
        operation="board-run",
        scope=str(season),
        window_start_utc=window_start,
        window_end_utc=window_end,
        parameters_hash=compute_parameters_hash(params),
    )
