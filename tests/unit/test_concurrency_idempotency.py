"""Tests for idempotency tracking for odds capture and pipeline runs."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from azure.core.exceptions import ResourceNotFoundError

from gbsv_nfl.concurrency.idempotency import (
    IdempotencyKey,
    IdempotencyRecord,
    IdempotencyTracker,
    board_run_key,
    compute_parameters_hash,
    model_pipeline_key,
    odds_capture_key,
)


class FakeBlobContainer:
    """Faithful fake of AzureBlobContainer for testing."""

    def __init__(self) -> None:
        self._blobs: dict[str, bytes] = {}

    def download_blob(self, name: str) -> bytes | None:
        return self._blobs.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self._blobs[name] = data

    def list_blobs(self) -> Iterator[str]:
        yield from self._blobs.keys()

    def get_blob_client(self, blob_name: str) -> Any:
        """Return a fake blob client that supports download_blob().readall()."""

        class FakeBlobClient:
            def __init__(self, container: FakeBlobContainer, name: str):
                self.container = container
                self.name = name

            def download_blob(self) -> object:
                data = self.container._blobs.get(self.name)
                if data is None:
                    raise ResourceNotFoundError()

                class FakeDownloadResult:
                    def __init__(self, data: bytes):
                        self.data = data

                    def readall(self) -> bytes:
                        return self.data

                return FakeDownloadResult(data)

            def upload_blob(
                self,
                data: bytes,
                *,
                overwrite: bool = True,
                metadata: dict[str, str] | None = None,
            ) -> None:
                if not overwrite and self.name in self.container._blobs:
                    raise RuntimeError("Blob exists")
                self.container._blobs[self.name] = data

        return FakeBlobClient(self, blob_name)

    @property
    def container_client(self) -> object:
        return self


def test_idempotency_key_to_string_is_deterministic() -> None:
    key = IdempotencyKey(
        operation="odds-capture",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 23, 59, 59, tzinfo=UTC),
        parameters_hash="abc123",
    )

    expected = "odds-capture:2026:2026-10-11T00:00:00+00:00:2026-10-11T23:59:59+00:00:abc123"
    assert key.to_string() == expected

    # Multiple calls return same value
    assert key.to_string() == key.to_string()


def test_idempotency_key_blob_name_is_unique() -> None:
    key1 = IdempotencyKey(
        operation="odds-capture",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 23, 59, 59, tzinfo=UTC),
        parameters_hash="abc123",
    )

    key2 = IdempotencyKey(
        operation="odds-capture",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 23, 59, 59, tzinfo=UTC),
        parameters_hash="xyz789",  # Different params
    )

    assert key1.blob_name() != key2.blob_name()
    assert key1.blob_name().startswith("idempotency/odds-capture/2026-10-11/")
    assert key1.blob_name().endswith(".json")


def test_idempotency_record_serialization() -> None:
    key = IdempotencyKey(
        operation="test-op",
        scope="test-scope",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 1, 0, tzinfo=UTC),
        parameters_hash="test-hash",
    )

    record = IdempotencyRecord(
        key=key,
        run_id="run-123",
        started_utc=datetime(2026, 10, 11, 0, 5, tzinfo=UTC),
        completed_utc=datetime(2026, 10, 11, 0, 10, tzinfo=UTC),
        success=True,
        result_summary={"count": 5, "value": 42},
    )

    data = record.to_dict()
    assert data["run_id"] == "run-123"
    assert data["success"] is True
    assert data["result_summary"] == {"count": 5, "value": 42}

    # Round-trip
    restored = IdempotencyRecord.from_dict(data)
    assert restored.run_id == record.run_id
    assert restored.key.operation == record.key.operation
    assert restored.success == record.success


def test_idempotency_tracker_check_existing_blob_hit(tmp_path: Path) -> None:
    mock_container = MagicMock()
    mock_blob_client = MagicMock()
    mock_container.get_blob_client.return_value = mock_blob_client

    # Existing record
    key = IdempotencyKey(
        operation="odds-capture",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 23, 59, 59, tzinfo=UTC),
        parameters_hash="abc123",
    )

    existing_record = IdempotencyRecord(
        key=key,
        run_id="existing-run",
        started_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        completed_utc=datetime(2026, 10, 11, 0, 30, tzinfo=UTC),
        success=True,
        result_summary={"captured": 10},
    )

    mock_blob_client.download_blob.return_value.readall.return_value = json.dumps(
        existing_record.to_dict()
    ).encode()

    tracker = IdempotencyTracker(mock_container)
    result = tracker.check_existing(key, force=False)

    assert result is not None
    assert result.run_id == "existing-run"
    assert result.success is True


def test_idempotency_tracker_check_existing_miss() -> None:
    mock_container = MagicMock()
    mock_blob_client = MagicMock()
    mock_container.get_blob_client.return_value = mock_blob_client
    mock_blob_client.download_blob.side_effect = ResourceNotFoundError()

    key = IdempotencyKey(
        operation="odds-capture",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 23, 59, 59, tzinfo=UTC),
        parameters_hash="new-hash",
    )

    tracker = IdempotencyTracker(mock_container)
    result = tracker.check_existing(key, force=False)

    assert result is None


def test_idempotency_tracker_force_bypasses_check() -> None:
    mock_container = MagicMock()

    key = IdempotencyKey(
        operation="odds-capture",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 23, 59, 59, tzinfo=UTC),
        parameters_hash="forced",
    )

    tracker = IdempotencyTracker(mock_container)
    result = tracker.check_existing(key, force=True)

    assert result is None
    # Should not even query blob storage
    mock_container.get_blob_client.assert_not_called()


def test_idempotency_tracker_record_completion_writes_blob() -> None:
    mock_container = MagicMock()
    mock_blob_client = MagicMock()
    mock_container.get_blob_client.return_value = mock_blob_client

    key = IdempotencyKey(
        operation="test-op",
        scope="test",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 1, 0, tzinfo=UTC),
        parameters_hash="record-test",
    )

    record = IdempotencyRecord(
        key=key,
        run_id="completed-run",
        started_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        completed_utc=datetime(2026, 10, 11, 0, 15, tzinfo=UTC),
        success=True,
        result_summary={"items": 25},
    )

    tracker = IdempotencyTracker(mock_container)
    tracker.record_completion(record)

    mock_blob_client.upload_blob.assert_called_once()
    call_args = mock_blob_client.upload_blob.call_args
    uploaded_data = call_args[0][0]
    assert b"completed-run" in uploaded_data
    assert b"items" in uploaded_data


def test_idempotency_tracker_local_cache() -> None:
    """Tracker should cache records to avoid repeated blob lookups."""
    mock_container = MagicMock()
    mock_blob_client = MagicMock()
    mock_container.get_blob_client.return_value = mock_blob_client

    key = IdempotencyKey(
        operation="cache-test",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 1, 0, tzinfo=UTC),
        parameters_hash="cache",
    )

    record = IdempotencyRecord(
        key=key,
        run_id="cached-run",
        started_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        completed_utc=datetime(2026, 10, 11, 0, 5, tzinfo=UTC),
        success=True,
        result_summary={},
    )

    mock_blob_client.download_blob.return_value.readall.return_value = json.dumps(
        record.to_dict()
    ).encode()

    tracker = IdempotencyTracker(mock_container)

    # First call: blob lookup
    result1 = tracker.check_existing(key)
    assert result1 is not None
    assert result1.run_id == "cached-run"
    assert mock_blob_client.download_blob.call_count == 1

    # Second call: cache hit, no blob lookup
    result2 = tracker.check_existing(key)
    assert result2 is not None
    assert result2.run_id == "cached-run"
    assert mock_blob_client.download_blob.call_count == 1  # Still 1, not 2


def test_compute_parameters_hash_is_deterministic() -> None:
    params1 = {"region": "us", "max_events": 10}
    params2 = {"max_events": 10, "region": "us"}  # Different order

    hash1 = compute_parameters_hash(params1)
    hash2 = compute_parameters_hash(params2)

    assert hash1 == hash2
    assert len(hash1) == 16  # Truncated SHA256


def test_odds_capture_key_generation() -> None:
    start = datetime(2026, 10, 11, 0, 0, tzinfo=UTC)
    end = datetime(2026, 10, 11, 23, 59, 59, tzinfo=UTC)

    key = odds_capture_key(
        season=2026,
        capture_start_utc=start,
        capture_end_utc=end,
        region="us,eu",
        max_events=5,
    )

    assert key.operation == "odds-capture"
    assert key.scope == "2026"
    assert key.window_start_utc == start
    assert key.window_end_utc == end
    assert len(key.parameters_hash) == 16


def test_model_pipeline_key_generation() -> None:
    run_date = datetime(2026, 10, 11, 14, 30, tzinfo=UTC)

    key = model_pipeline_key(
        season=2026,
        run_date=run_date,
        window_key="kickoff:2026-10-11-18:00",
        train_min_season=2020,
        weather_limit=3,
    )

    assert key.operation == "model-pipeline"
    assert key.scope == "2026"
    # Window should be day-level
    assert key.window_start_utc == datetime(2026, 10, 11, 0, 0, tzinfo=UTC)
    assert key.window_end_utc == datetime(2026, 10, 12, 0, 0, tzinfo=UTC)


def test_model_pipeline_key_includes_window_key() -> None:
    """Different window_key values on same day produce different idempotency keys."""
    run_date = datetime(2026, 10, 11, 14, 30, tzinfo=UTC)

    key1 = model_pipeline_key(
        season=2026,
        run_date=run_date,
        window_key="kickoff:2026-10-11-18:00",
        train_min_season=2020,
        weather_limit=3,
    )

    key2 = model_pipeline_key(
        season=2026,
        run_date=run_date,
        window_key="kickoff:2026-10-11-20:30",  # Different kickoff window
        train_min_season=2020,
        weather_limit=3,
    )

    key3 = model_pipeline_key(
        season=2026,
        run_date=run_date,
        window_key="daily:2026-10-11",  # Daily window
        train_min_season=2020,
        weather_limit=3,
    )

    # All have different parameters hashes due to different window_key
    assert key1.parameters_hash != key2.parameters_hash
    assert key1.parameters_hash != key3.parameters_hash
    assert key2.parameters_hash != key3.parameters_hash

    # Therefore different blob names
    assert key1.blob_name() != key2.blob_name()
    assert key1.blob_name() != key3.blob_name()


def test_model_pipeline_key_same_window_produces_same_key() -> None:
    """Same window_key on same day produces same idempotency key."""
    run_date1 = datetime(2026, 10, 11, 14, 30, tzinfo=UTC)
    run_date2 = datetime(2026, 10, 11, 18, 45, tzinfo=UTC)  # Same day, different time

    key1 = model_pipeline_key(
        season=2026,
        run_date=run_date1,
        window_key="kickoff:2026-10-11-18:00",
        train_min_season=2020,
        weather_limit=3,
    )

    key2 = model_pipeline_key(
        season=2026,
        run_date=run_date2,
        window_key="kickoff:2026-10-11-18:00",  # Same window key
        train_min_season=2020,
        weather_limit=3,
    )

    # Same parameters hash and blob name (idempotent within same window)
    assert key1.parameters_hash == key2.parameters_hash
    assert key1.blob_name() == key2.blob_name()


def test_board_run_key_groups_into_5min_windows() -> None:
    """Board runs within same 5-minute window should have same key."""
    time1 = datetime(2026, 10, 11, 14, 32, 15, tzinfo=UTC)
    time2 = datetime(2026, 10, 11, 14, 33, 45, tzinfo=UTC)
    time3 = datetime(2026, 10, 11, 14, 35, 10, tzinfo=UTC)  # Next window

    key1 = board_run_key(season=2026, run_time=time1, capture_limit=1)
    key2 = board_run_key(season=2026, run_time=time2, capture_limit=1)
    key3 = board_run_key(season=2026, run_time=time3, capture_limit=1)

    assert key1.window_start_utc == datetime(2026, 10, 11, 14, 30, tzinfo=UTC)
    assert key2.window_start_utc == datetime(2026, 10, 11, 14, 30, tzinfo=UTC)
    assert key3.window_start_utc == datetime(2026, 10, 11, 14, 35, tzinfo=UTC)

    # Same window = same blob
    assert key1.blob_name() == key2.blob_name()
    assert key1.blob_name() != key3.blob_name()


def test_idempotency_tracker_fallback_to_local_filesystem(tmp_path: Path) -> None:
    """When blob storage unavailable, use local filesystem."""
    tracker = IdempotencyTracker(None)  # No container

    key = IdempotencyKey(
        operation="local-test",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 1, 0, tzinfo=UTC),
        parameters_hash="local-hash",
    )

    record = IdempotencyRecord(
        key=key,
        run_id="local-run",
        started_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        completed_utc=datetime(2026, 10, 11, 0, 10, tzinfo=UTC),
        success=True,
        result_summary={"local": True},
    )

    # Record completion writes to local filesystem
    tracker.record_completion(record)

    # Check reads from local filesystem
    retrieved = tracker.check_existing(key)
    assert retrieved is not None
    assert retrieved.run_id == "local-run"
    assert retrieved.success is True


def test_idempotency_tracker_with_faithful_blob_container_fake(tmp_path: Path) -> None:
    """Test with faithful fake that mimics AzureBlobContainer wrapper."""
    fake_container = FakeBlobContainer()
    tracker = IdempotencyTracker(fake_container, data_dir=tmp_path)

    key = IdempotencyKey(
        operation="wrapper-test",
        scope="2026",
        window_start_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2026, 10, 11, 1, 0, tzinfo=UTC),
        parameters_hash="wrapper-hash",
    )

    # First check: miss
    result = tracker.check_existing(key, force=False)
    assert result is None

    # Record completion
    record = IdempotencyRecord(
        key=key,
        run_id="wrapper-run",
        started_utc=datetime(2026, 10, 11, 0, 0, tzinfo=UTC),
        completed_utc=datetime(2026, 10, 11, 0, 10, tzinfo=UTC),
        success=True,
        result_summary={"wrapper": True},
    )
    tracker.record_completion(record)

    # Second check: hit
    result = tracker.check_existing(key, force=False)
    assert result is not None
    assert result.run_id == "wrapper-run"
    assert result.success is True

    # Verify blob was written with correct API
    blob_name = key.blob_name()
    blob_data = fake_container.download_blob(blob_name)
    assert blob_data is not None
    assert b"wrapper-run" in blob_data
