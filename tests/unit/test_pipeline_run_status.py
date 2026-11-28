"""/api/pipeline/status reads real run manifests (local and blob), not no_pipeline_runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from gbsv_nfl.pipeline.run_status import collect_pipeline_status
from gbsv_nfl.storage.blob_sync import BlobContainer

NOW = datetime(2026, 10, 19, 21, 0, tzinfo=UTC)


class FakeBlob:
    def __init__(self, blobs: dict[str, dict[str, Any]]) -> None:
        self.blobs = {k: json.dumps(v).encode() for k, v in blobs.items()}
        self.requested: list[str] = []

    def download_blob(self, name: str) -> bytes | None:
        self.requested.append(name)
        return self.blobs.get(name)


def _fake(blobs: dict[str, dict[str, Any]]) -> tuple[FakeBlob, BlobContainer]:
    f = FakeBlob(blobs)
    return f, cast(BlobContainer, f)


def test_empty_reports_no_runs(tmp_path: Path) -> None:
    _, c = _fake({})
    assert collect_pipeline_status(tmp_path, c, now_utc=NOW)["status"] == "no_pipeline_runs"


def test_reads_blob_runs_when_local_dir_missing(tmp_path: Path) -> None:
    _, c = _fake(
        {
            "pipeline/2026-10-19/pipeline_run.json": {
                "window_type": "daily",
                "run_completed_utc": "2026-10-19T08:08:18+00:00",
            },
            "pipeline/2026-10-18/pipeline_run.json": {"window_type": "kickoff_t60"},
        }
    )
    out = collect_pipeline_status(tmp_path, c, now_utc=NOW)
    assert out["status"] == "ok"
    assert out["last_any_run"]["date_dir"] == "2026-10-19"
    assert out["last_daily_run"]["date_dir"] == "2026-10-19"
    assert out["last_kickoff_run"]["date_dir"] == "2026-10-18"
    assert out["sources"] == {"local": 0, "blob": 2}


def test_local_runs_win_and_skip_blob_fetch(tmp_path: Path) -> None:
    d = tmp_path / "pipeline" / "2026-10-19"
    d.mkdir(parents=True)
    (d / "pipeline_run.json").write_text(json.dumps({"window_type": "daily_local"}))
    f, c = _fake({"pipeline/2026-10-19/pipeline_run.json": {"window_type": "daily_blob"}})
    out = collect_pipeline_status(tmp_path, c, now_utc=NOW)
    assert out["last_daily_run"]["window_type"] == "daily_local"
    assert "pipeline/2026-10-19/pipeline_run.json" not in f.requested


def test_works_without_blob(tmp_path: Path) -> None:
    out = collect_pipeline_status(tmp_path, None, now_utc=NOW)
    assert out["status"] == "no_pipeline_runs"


def test_daily_record_survives_later_kickoff_run_same_day(tmp_path: Path) -> None:
    _, c = _fake(
        {
            "pipeline/2026-10-19/pipeline_run.json": {
                "window_type": "kickoff",
                "run_completed_utc": "2026-10-19T17:32:00+00:00",
            },
            "pipeline/2026-10-19/pipeline_run_daily.json": {
                "window_type": "daily",
                "run_completed_utc": "2026-10-19T04:40:00+00:00",
            },
            "pipeline/2026-10-14/pipeline_run.json": {
                "window_type": "daily",
                "run_completed_utc": "2026-10-14T07:34:00+00:00",
            },
        }
    )
    status = collect_pipeline_status(tmp_path, c, now_utc=NOW)
    assert status["last_daily_run"]["run_completed_utc"] == "2026-10-19T04:40:00+00:00"
    assert status["last_any_run"]["window_type"] == "kickoff"
    assert status["total_run_dates"] == 2


def test_kickoff_bootstrap_and_postgame_trains_count_as_last_daily_run(tmp_path: Path) -> None:
    _, c = _fake(
        {
            "pipeline/2026-10-19/pipeline_run.json": {
                "window_type": "kickoff",
                "train_models": False,
                "run_completed_utc": "2026-10-19T20:00:00+00:00",
            },
            "pipeline/2026-10-19/pipeline_run_daily.json": {
                "window_type": "kickoff-bootstrap",
                "train_models": True,
                "run_completed_utc": "2026-10-19T19:00:00+00:00",
            },
            "pipeline/2026-10-17/pipeline_run.json": {
                "window_type": "daily",
                "train_models": True,
                "run_completed_utc": "2026-10-17T05:00:00+00:00",
            },
        }
    )
    out = collect_pipeline_status(tmp_path, c, now_utc=NOW)
    assert out["last_daily_run"]["window_type"] == "kickoff-bootstrap"
    assert out["last_daily_run"]["date_dir"] == "2026-10-19"


def test_train_flag_counts_even_without_daily_window_type(tmp_path: Path) -> None:
    _, c = _fake(
        {
            "pipeline/2026-10-19/pipeline_run_daily.json": {
                "window_type": "postgame",
                "train_models": True,
            },
            "pipeline/2026-10-18/pipeline_run.json": {"window_type": "daily"},
        }
    )
    out = collect_pipeline_status(tmp_path, c, now_utc=NOW)
    assert out["last_daily_run"]["date_dir"] == "2026-10-19"


def test_predict_only_runs_do_not_count_as_daily(tmp_path: Path) -> None:
    _, c = _fake(
        {
            "pipeline/2026-10-19/pipeline_run.json": {
                "window_type": "kickoff",
                "train_models": False,
            },
        }
    )
    assert collect_pipeline_status(tmp_path, c, now_utc=NOW)["last_daily_run"] is None
