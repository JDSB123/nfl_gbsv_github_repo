"""Synthetic test-only artifact bundles; publication never contacts external storage."""

from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.pipeline import timers
from gbsv_nfl.settings import Settings


class MemoryContainer:
    def __init__(self, *, fail: bool = False) -> None:
        self.blobs: dict[str, bytes] = {}
        self.fail = fail

    def upload_blob(self, name: str, data: bytes) -> None:
        if self.fail:
            raise RuntimeError("test-only storage unavailable")
        self.blobs[name] = data


def _bundle(data_dir: Path, date: str = "2026-10-11") -> dict[str, Any]:
    directory = data_dir / "pipeline" / date
    directory.mkdir(parents=True)
    for name in timers._PIPELINE_PUBLICATION_FILES:
        (directory / name).write_text('{"synthetic_test_only": true}')
    return {"result": {"pipeline_dir": str(directory)}}


@pytest.mark.parametrize("window_type", ["daily", "kickoff"])
def test_uploads_complete_pipeline_bundle_and_commits_manifest_last(
    tmp_path: Path,
    window_type: str,
) -> None:
    settings = Settings(gbsv_nfl_data_dir=tmp_path)
    result = _bundle(tmp_path)
    container = MemoryContainer()
    uploaded = timers._upload_pipeline_artifacts_after_execution(
        settings,
        result,
        window_type,
        "test-only-window",
        container=container,
    )
    assert uploaded["status"] == "success" and uploaded["uploaded_count"] == 4
    assert set(container.blobs) == {
        f"pipeline/2026-10-11/{name}" for name in timers._PIPELINE_PUBLICATION_FILES
    }
    assert list(container.blobs)[-1].endswith("/pipeline_run.json")


def test_retry_does_not_substitute_unrelated_newer_pipeline_bundle(tmp_path: Path) -> None:
    settings = Settings(gbsv_nfl_data_dir=tmp_path)
    result = _bundle(tmp_path)
    _bundle(tmp_path, "2026-10-12")
    container = MemoryContainer()
    uploaded = timers._upload_pipeline_artifacts_after_execution(
        settings,
        result,
        "daily",
        "test-only-window",
        container=container,
    )
    assert uploaded["status"] == "success"
    assert all(name.startswith("pipeline/2026-10-11/") for name in container.blobs)


@pytest.mark.parametrize("failure", ["missing_path", "missing_directory", "incomplete_bundle"])
def test_missing_required_bundle_cannot_be_reported_as_success_or_skipped(
    tmp_path: Path,
    failure: str,
) -> None:
    settings = Settings(gbsv_nfl_data_dir=tmp_path)
    if failure == "missing_path":
        result: dict[str, Any] = {"result": {}}
    elif failure == "missing_directory":
        result = {"result": {"pipeline_dir": str(tmp_path / "pipeline/2026-10-11")}}
    else:
        result = _bundle(tmp_path)
        (Path(result["result"]["pipeline_dir"]) / "features.json").unlink()
    container = MemoryContainer()
    uploaded = timers._upload_pipeline_artifacts_after_execution(
        settings,
        result,
        "daily",
        "test-only-window",
        container=container,
    )
    assert uploaded["status"] == "failed"
    assert uploaded["failure_kind"] == "artifact_bundle_unavailable"
    assert uploaded["retryable"] is False and not container.blobs


def test_upload_failure_retains_retryable_state(tmp_path: Path) -> None:
    settings = Settings(gbsv_nfl_data_dir=tmp_path)
    result = _bundle(tmp_path)
    uploaded = timers._upload_pipeline_artifacts_after_execution(
        settings,
        result,
        "daily",
        "test-only-window",
        container=MemoryContainer(fail=True),
    )
    assert uploaded["status"] == "failed" and uploaded["failure_kind"] == "upload_failed"
    assert uploaded["retryable"] is True
    assert "test-only storage unavailable" in uploaded["error"]


def test_unconfigured_local_publication_is_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(timers, "open_publish_container", lambda: None)
    uploaded = timers._upload_pipeline_artifacts_after_execution(
        Settings(gbsv_nfl_data_dir=tmp_path),
        {},
        "daily",
        "test-only-window",
    )
    assert uploaded == {"status": "not_required", "reason": "no publication target configured"}
