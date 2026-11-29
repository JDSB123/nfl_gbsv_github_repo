"""Synthetic test-only faults for compute/publish recovery; no external services."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import azure.functions as func
import pytest
from azure.core.exceptions import ResourceNotFoundError

from gbsv_nfl.concurrency.idempotency import (
    IdempotencyRecord,
    IdempotencyTracker,
    model_pipeline_key,
)
from gbsv_nfl.pipeline import run_requests, timers
from gbsv_nfl.settings import Settings

NOW = datetime(2026, 10, 19, 21, 50, tzinfo=UTC)
MARKER = "TEST_ONLY_PUBLICATION_ERROR"


@pytest.fixture(autouse=True)
def _stack_b_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests exercise Stack B runs, which production only does when re-enabled
    (GBSV_NFL_STACK_B_ENABLED=true, the rollback path; ADR_RETIRE_STACK_B)."""
    monkeypatch.setenv("GBSV_NFL_STACK_B_ENABLED", "true")


class MemoryContainer:
    def __init__(self, failures: int = 0) -> None:
        self.blobs: dict[str, bytes] = {}
        self.failures = failures
        self.artifact_attempts: list[str] = []

    def upload_blob(self, name: str, data: bytes) -> None:
        if name.startswith("pipeline/"):
            self.artifact_attempts.append(name)
            if name.endswith("/predictions.json") and self.failures:
                self.failures -= 1
                raise RuntimeError(f"https://example.invalid/?apiKey={MARKER}")
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def list_blobs(self) -> list[str]:
        return list(self.blobs)

    def get_blob_client(self, name: str) -> Any:
        def download() -> Any:
            if name not in self.blobs:
                raise ResourceNotFoundError()
            return SimpleNamespace(readall=lambda: self.blobs[name])

        def upload(data: bytes, **kwargs: Any) -> None:
            self.blobs[name] = data

        return SimpleNamespace(download_blob=download, upload_blob=upload)


def _bundle(data_dir: Path, generation: int, when: datetime = NOW) -> dict[str, Any]:
    directory = data_dir / "pipeline" / when.date().isoformat()
    directory.mkdir(parents=True, exist_ok=True)
    for name in timers._PIPELINE_PUBLICATION_FILES:
        (directory / name).write_text(json.dumps({"test_only_generation": generation}))
    return {
        "pipeline_dir": str(directory),
        "dataset_row_count": 1,
        "prediction_count": 1,
        "model_quality": "synthetic-test-only",
    }


@pytest.fixture
def computation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Settings, list[int]]:
    calls: list[int] = []

    def run(**kwargs: Any) -> dict[str, Any]:
        calls.append(len(calls) + 1)
        return _bundle(tmp_path, calls[-1], kwargs["now_utc"])

    monkeypatch.setattr(timers, "run_model_pipeline", run)
    monkeypatch.setattr(timers, "write_snapshot", lambda *args: None)
    return Settings(gbsv_nfl_data_dir=tmp_path), calls


def _run(
    settings: Settings, container: MemoryContainer | None, when: datetime = NOW
) -> dict[str, Any]:
    return timers.run_model_pipeline_with_idempotency(
        settings,
        2026,
        when,
        container,
        "daily:test-only-publication",
        False,
        idempotency_date=NOW,
    )


def test_partial_upload_retries_computation_once_then_reuses_published_success(
    computation: tuple[Settings, list[int]],
) -> None:
    settings, calls = computation
    container = MemoryContainer(failures=1)
    first = _run(settings, container)
    assert first["status"] == "publication_failed"
    assert first["computation_status"] == "completed"
    assert first["upload_status"]["failure_kind"] == "upload_failed"
    assert not any(name.endswith("/pipeline_run.json") for name in container.blobs)
    key = model_pipeline_key(2026, NOW, "daily:test-only-publication", 2018, 3)
    pending = IdempotencyTracker(container, settings.gbsv_nfl_data_dir).check_existing(key)
    assert pending and pending.success and pending.publication
    assert pending.publication["status"] == "failed"
    assert MARKER not in json.dumps(pending.to_dict())

    second = _run(settings, container, NOW + timedelta(minutes=15))
    assert second["status"] == "republished" and second["computation_status"] == "reused"
    assert second["run_id"] == first["run_id"]
    assert second["upload_status"]["attempts"] == 2
    assert "error" not in second["upload_status"]
    assert "failure_kind" not in second["upload_status"]
    assert container.artifact_attempts[-1].endswith("/pipeline_run.json")
    attempts = len(container.artifact_attempts)
    third = _run(settings, container, NOW + timedelta(minutes=30))
    assert third["status"] == "idempotent" and third["publication_status"] == "success"
    assert len(container.artifact_attempts) == attempts
    assert calls == [1]


@pytest.mark.parametrize("change", ["missing", "replaced"])
def test_missing_or_replaced_bundle_recomputes_before_publication(
    computation: tuple[Settings, list[int]],
    change: str,
) -> None:
    settings, calls = computation
    container = MemoryContainer(failures=1)
    first = _run(settings, container)
    path = Path(first["result"]["pipeline_dir"]) / "predictions.json"
    if change == "missing":
        path.unlink()
    else:
        path.write_text('{"test_only_unrelated_run": true}')
    second = _run(settings, container, NOW + timedelta(minutes=15))
    assert second["status"] == "executed" and second["computation_status"] == "completed"
    assert second["publication_status"] == "success"
    assert calls == [1, 2]
    assert json.loads(container.blobs[path.relative_to(settings.gbsv_nfl_data_dir).as_posix()]) == {
        "test_only_generation": 2
    }


def test_absent_new_bundle_stays_failed_and_does_not_publish_other_date(
    computation: tuple[Settings, list[int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, _ = computation
    unrelated = _bundle(settings.gbsv_nfl_data_dir, 99, NOW + timedelta(days=1))
    missing = {**unrelated, "pipeline_dir": str(settings.gbsv_nfl_data_dir / "pipeline/2026-10-19")}
    monkeypatch.setattr(timers, "run_model_pipeline", lambda **kwargs: missing)
    container = MemoryContainer()
    result = _run(settings, container)
    assert result["status"] == "publication_failed"
    assert result["upload_status"]["failure_kind"] == "artifact_bundle_unavailable"
    assert result["upload_status"]["retryable"] is False
    assert container.artifact_attempts == []
    assert timers._schedule_publication_retry(container, 2026, NOW, result) is None


def test_legacy_success_without_publication_receipt_recomputes(
    computation: tuple[Settings, list[int]],
) -> None:
    settings, calls = computation
    container = MemoryContainer()
    legacy = IdempotencyRecord(
        key=model_pipeline_key(2026, NOW, "daily:test-only-publication", 2018, 3),
        run_id="test-only-legacy",
        started_utc=NOW,
        completed_utc=NOW,
        success=True,
        result_summary=_bundle(settings.gbsv_nfl_data_dir, 99),
    )
    IdempotencyTracker(container, settings.gbsv_nfl_data_dir).record_completion(legacy)
    result = _run(settings, container)
    assert result["status"] == "executed" and result["publication_status"] == "success"
    assert calls == [1]


def test_no_publication_target_is_explicit_local_success(
    computation: tuple[Settings, list[int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, calls = computation
    publish = MagicMock(side_effect=AssertionError("local execution must not publish"))
    monkeypatch.setattr(timers, "_upload_pipeline_artifacts_after_execution", publish)
    first = _run(settings, None)
    second = _run(settings, None)
    assert first["status"] == "executed" and second["status"] == "idempotent"
    assert first["publication_status"] == second["publication_status"] == "not_required"
    assert calls == [1]
    publish.assert_not_called()


def test_publication_retries_are_bounded(
    computation: tuple[Settings, list[int]],
) -> None:
    settings, calls = computation
    container = MemoryContainer(failures=100)
    for attempt in range(1, timers.MAX_PUBLICATION_ATTEMPTS + 1):
        result = _run(settings, container, NOW + timedelta(minutes=attempt))
        assert result["status"] == "publication_failed"
        assert result["upload_status"]["attempts"] == attempt
    uploads = len(container.artifact_attempts)
    result = _run(settings, container)
    assert result["status"] == "publication_failed" and not result["upload_status"]["retryable"]
    assert len(container.artifact_attempts) == uploads and calls == [1]
    assert timers._schedule_publication_retry(container, 2026, NOW, result) is None


def test_scheduled_publication_retry_preserves_original_window_across_midnight(
    computation: tuple[Settings, list[int]],
) -> None:
    settings, calls = computation
    container = MemoryContainer(failures=1)
    failed = _run(settings, container)
    request = timers._schedule_publication_retry(container, 2026, NOW, failed)
    assert request is not None
    assert timers._schedule_publication_retry(container, 2026, NOW, failed) is None
    retried = timers._run_queued_manual_request(settings, NOW + timedelta(hours=3), container)
    assert retried is not None and retried["result"]["status"] == "republished"
    assert retried["window_key"] == failed["window_key"]
    assert calls == [1]
    status = run_requests.get_request_status(container, request["request_id"])
    assert status and status["state"] == "completed"
    assert timers._schedule_publication_retry(container, 2026, NOW, retried["result"]) is None


def test_forced_manual_request_requeues_upload_without_repeating_forced_computation(
    computation: tuple[Settings, list[int]],
) -> None:
    settings, calls = computation
    container = MemoryContainer(failures=1)
    request = run_requests.enqueue_request(
        container, mode="train", season=2026, force=True, now=NOW
    )
    first = timers._run_queued_manual_request(settings, NOW, container)
    status = run_requests.get_request_status(container, request["request_id"])
    assert status and status["state"] == "queued" and status["publication_attempts"] == 1
    assert first and first["result"]["status"] == "publication_failed"
    second = timers._run_queued_manual_request(settings, NOW + timedelta(minutes=20), container)
    status = run_requests.get_request_status(container, request["request_id"])
    assert status and status["state"] == "completed"
    assert second and second["result"]["status"] == "republished"
    assert first["window_key"] == second["window_key"] and calls == [1]


@pytest.mark.parametrize(
    ("state", "http_status"), [("publication_failed", 503), ("republished", 200)]
)
def test_sync_trigger_surfaces_publication_failure_and_releases_existing_lock(
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    http_status: int,
) -> None:
    import function_app

    lock = MagicMock()
    monkeypatch.setattr(function_app, "open_container", lambda: MemoryContainer())
    monkeypatch.setattr("azure.identity.DefaultAzureCredential", MagicMock())
    monkeypatch.setattr("azure.storage.blob.BlobServiceClient", MagicMock())
    monkeypatch.setattr("gbsv_nfl.concurrency.locks.DistributedLock", MagicMock(return_value=lock))
    monkeypatch.setattr(
        timers, "run_model_pipeline_with_idempotency", lambda **kwargs: {"status": state}
    )
    retry = MagicMock()
    monkeypatch.setattr(timers, "_schedule_publication_retry", retry)
    response = function_app.manual_pipeline_trigger(
        func.HttpRequest(
            method="POST",
            url="https://example.invalid/api/pipeline/trigger",
            body=b"",
            params={"season": "2026", "mode": "train", "sync": "true"},
        )
    )
    assert response.status_code == http_status
    assert json.loads(response.get_body())["status"] == state
    assert retry.call_count == int(state == "publication_failed")
    lock.acquire.assert_called_once_with(wait=False)
    lock.release.assert_called_once()
