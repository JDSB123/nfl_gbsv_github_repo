"""Training is decoupled from the 15-minute scoring timer (2026-11-02 incident).

PR 1146 edited ``models/stats_ensemble.py`` (board-time only). The artifact
fingerprint hashed all of ``models/``, so the cached model was rejected and the
scoring timer retrained inline for 35-44 minutes, skipping the ticks before MNF.
"""

from __future__ import annotations

import gzip
import json
import logging
import pickle
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from gbsv_nfl.pipeline import model_artifacts as ma
from gbsv_nfl.pipeline import run_requests as rr
from gbsv_nfl.pipeline import timers
from gbsv_nfl.pipeline.training_schedule import (
    decoupled_training_enabled,
    final_game_ids,
    training_input_signature,
)
from gbsv_nfl.storage.train_checkpoint import TrainCheckpoint, read_checkpoint_state
from gbsv_nfl.telemetry import record_model_run_duration

NOW = datetime(2026, 11, 2, 23, 45, tzinfo=UTC)


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def list_blobs(self) -> list[str]:
        return list(self.blobs)


def _record(game_id: str, home: int | None = None, away: int | None = None) -> Any:
    status = "final" if home is not None else "scheduled"
    return SimpleNamespace(
        game=SimpleNamespace(game_id=game_id, status=status), home_score=home, away_score=away
    )


# -- root cause: fingerprint scope -------------------------------------------------


def test_fingerprint_covers_training_closure_not_board_time_models() -> None:
    files = {p.as_posix().split("gbsv_nfl/", 1)[1] for p in ma.training_fingerprint_files()}
    assert {"models/baseline.py", "models/bakeoff.py", "features/builder.py"} <= files
    assert {"pipeline/model_pipeline.py", "pipeline/model_artifacts.py"} <= files
    # Board-time stats overlay (PR 1146 touched this) must not invalidate the train.
    assert "models/stats_ensemble.py" not in files
    assert "models/stats_joint.py" not in files


def test_fingerprint_ignores_board_time_model_edit(tmp_path: Path) -> None:
    package = tmp_path / "gbsv_nfl"
    for rel, body in {
        "models/__init__.py": "",
        "features/__init__.py": "",
        "models/baseline.py": "from gbsv_nfl.features.builder import x\n",
        "models/bakeoff.py": "def f():\n    from gbsv_nfl.models import learners\n",
        "models/learners.py": "",
        "models/quality.py": "",
        "models/feature_policy.py": "",
        "models/stats_ensemble.py": "A = 1\n",
        "features/builder.py": "x = 1\n",
        "pipeline/model_pipeline.py": "",
        "pipeline/model_artifacts.py": "",
    }.items():
        path = package / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    names = {p.relative_to(package).as_posix() for p in ma.training_fingerprint_files(package)}
    assert "models/learners.py" in names  # function-local import is followed
    assert "features/builder.py" in names
    assert "models/stats_ensemble.py" not in names


# -- scoring side ------------------------------------------------------------------


def test_decoupled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GBSV_NFL_DECOUPLED_TRAINING", raising=False)
    assert decoupled_training_enabled()
    monkeypatch.setenv("GBSV_NFL_DECOUPLED_TRAINING", "false")
    assert not decoupled_training_enabled()


def _artifact(trained: datetime, fingerprint: str) -> ma.PredictionArtifact:
    return ma.PredictionArtifact(
        manifest_version=ma.MANIFEST_VERSION,
        trained_at_utc=trained,
        season=2026,
        train_min_season=2015,
        training_data_hash="h",
        dataset_row_count=1,
        model_input_policy_version="pre_event_inputs_v1",
        prediction_count=1,
        target_count=15,
        artifact_path="x",
        model_code_fingerprint=fingerprint,
    )


def test_stale_artifact_served_for_fingerprint_mismatch(tmp_path: Path) -> None:
    artifact = _artifact(NOW - timedelta(hours=17), "old-deploy")
    with (
        patch.object(ma, "_read_local", return_value=(artifact, [{"p": 1}])),
        patch.object(ma, "_hydrate_from_blob", return_value=None),
    ):
        assert ma.load_latest_prediction_artifact(tmp_path, 2026, now_utc=NOW) is None
        stale = ma.load_stale_prediction_artifact(tmp_path, 2026, now_utc=NOW)
    assert stale is not None
    assert stale[2].startswith("model code fingerprint mismatch")


def test_stale_artifact_never_served_across_policy_or_too_old(tmp_path: Path) -> None:
    policy = replace(
        _artifact(NOW - timedelta(hours=1), "old"), model_input_policy_version="other"
    )
    ancient = _artifact(NOW - ma.STALE_SERVE_MAX_AGE - timedelta(hours=1), "old")
    for artifact in (policy, ancient):
        with (
            patch.object(ma, "_read_local", return_value=(artifact, [{"p": 1}])),
            patch.object(ma, "_hydrate_from_blob", return_value=None),
        ):
            assert (
                ma.load_stale_prediction_artifact(
                    tmp_path,
                    2026,
                    now_utc=NOW,
                    model_input_policy_version="pre_event_inputs_v1",
                )
                is None
            )


def test_scoring_queues_train_when_artifact_fingerprint_is_stale() -> None:
    c = FakeContainer()
    manifest = {"model_code_fingerprint": "old", "trained_at_utc": NOW.isoformat()}
    with patch.object(ma, "latest_blob_manifest", return_value=manifest):
        first = timers._queue_train_if_artifact_stale(c, 2026, NOW)
        second = timers._queue_train_if_artifact_stale(c, 2026, NOW)
    assert first is not None and first["mode"] == "train"
    assert second is None  # one queued request at a time
    current = {
        "model_code_fingerprint": ma.model_code_fingerprint(),
        "trained_at_utc": NOW.isoformat(),
    }
    with patch.object(ma, "latest_blob_manifest", return_value=current):
        assert timers._queue_train_if_artifact_stale(FakeContainer(), 2026, NOW) is None


def test_scoring_tick_skips_daily_window_when_decoupled() -> None:
    settings = SimpleNamespace(gbsv_nfl_data_dir="/tmp/x", store_backend="sql")
    run = MagicMock()
    daily = MagicMock()
    with (
        patch.object(timers, "RawObjectStore"),
        patch.object(timers, "_hydrate_live_odds_if_needed", return_value=False),
        patch.object(timers, "detect_upcoming_kickoff_windows", return_value=[]),
        patch.object(timers, "get_daily_pipeline_window", daily),
        patch.object(timers, "_latest_board_age_seconds", return_value=60.0),
        patch.object(timers, "_run_refresh_slot", return_value=None),
        patch.object(timers, "_queue_postgame_train", return_value=None),
        patch.object(timers, "run_model_pipeline_with_idempotency", run),
    ):
        timers.check_and_run_model_pipeline_windows(cast(Any, settings), NOW, FakeContainer())
    daily.assert_not_called()
    run.assert_not_called()


# -- training side -----------------------------------------------------------------


def _train_tick(c: FakeContainer, run: MagicMock, daily: Any = None) -> dict[str, Any]:
    settings = SimpleNamespace(gbsv_nfl_data_dir="/tmp/x", store_backend="sql")
    with (
        patch.object(timers, "RawObjectStore"),
        patch.object(timers, "get_daily_pipeline_window", return_value=daily),
        patch.object(timers, "is_daily_pipeline_window", return_value=False),
        patch.object(timers, "train_inputs_unchanged", return_value=False),
        patch.object(timers, "run_model_pipeline_with_idempotency", run),
    ):
        return timers.check_and_run_model_training(cast(Any, settings), NOW, c)


def test_train_timer_runs_queued_train_request() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    run = MagicMock(return_value={"status": "executed", "run_id": "r1", "result": {}})
    out = _train_tick(c, run)
    run.assert_called_once()
    assert run.call_args.kwargs["window_key"].startswith("daily:manual:2026:")
    assert out["windows"][-1]["window_type"] == "manual_request"
    status = rr.get_request_status(c, req["request_id"])
    assert status is not None and status["state"] == "completed"


def test_train_timer_ignores_predict_requests() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="predict", season=2026, force=False, now=NOW)
    run = MagicMock()
    _train_tick(c, run)
    run.assert_not_called()
    status = rr.get_request_status(c, req["request_id"])
    assert status is not None and status["state"] == "queued"


def test_train_timer_runs_daily_window_and_requeues_deferral() -> None:
    c = FakeContainer()
    daily = SimpleNamespace(window_key="daily:2026:2026-11-03")
    run = MagicMock(return_value={"status": "deferred", "attempt": 1, "run_id": "r1"})
    out = _train_tick(c, run, daily=daily)
    assert run.call_args.kwargs["window_key"] == "daily:2026:2026-11-03"
    assert out["windows"][0]["window_type"] == "daily"
    assert rr.has_queued_request(c, mode="train", season=2026)  # resume queued


def test_unchanged_inputs_skip_queued_train_request() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    forced = rr.enqueue_request(
        c, mode="train", season=2026, force=True, now=NOW + timedelta(seconds=1)
    )
    with patch.object(timers, "train_inputs_unchanged", return_value=True):
        skipped = timers._skip_unchanged_train_requests(c, 2026, NOW, MagicMock())
    assert skipped == 1
    status = rr.get_request_status(c, req["request_id"])
    assert status is not None and status["run_status"] == "skipped_inputs_unchanged"
    assert rr.get_request_status(c, forced["request_id"])["state"] == "queued"  # type: ignore[index]


def test_train_inputs_unchanged_uses_checkpoint_signature() -> None:
    c = FakeContainer()
    from gbsv_nfl.pipeline.model_pipeline import train_checkpoint_key

    key = train_checkpoint_key(2026, 2015, False)
    records = [_record("g1", 20, 17), _record("g2")]
    state = {
        "completed": True,
        "key": key,
        "input_signature": training_input_signature(key, records),
    }
    c.upload_blob("predictions-cache/v2/season-2026/train-checkpoint/state.json",
                  json.dumps(state).encode())
    manifest = {
        "model_code_fingerprint": ma.model_code_fingerprint(),
        "trained_at_utc": (NOW - timedelta(hours=2)).isoformat(),
    }
    schedules = MagicMock()
    schedules.return_value.fetch.return_value.records = records
    with (
        patch.object(ma, "latest_blob_manifest", return_value=manifest),
        patch.object(timers, "NflverseSchedules", schedules),
    ):
        assert timers.train_inputs_unchanged(c, 2026, NOW, MagicMock())
        # A new final score changes the signature -> retrain.
        schedules.return_value.fetch.return_value.records = [
            _record("g1", 20, 17),
            _record("g2", 10, 3),
        ]
        assert not timers.train_inputs_unchanged(c, 2026, NOW, MagicMock())


def test_signature_and_final_ids() -> None:
    records = [_record("a", 1, 2), _record("b")]
    assert final_game_ids(records) == frozenset({"a"})
    assert training_input_signature("k", records) != training_input_signature("k2", records)


# -- checkpoint reuse --------------------------------------------------------------


def test_completed_checkpoint_rows_for_final_games_are_reused() -> None:
    c = FakeContainer()
    first = TrainCheckpoint(c, 2026, "key", NOW, final_game_ids=frozenset({"a", "b"}))
    first.put_row("a", {"x": 1})
    first.put_row("b", {"x": 2})
    first.put_row("c", {"x": 3})  # not final then
    first.flush()
    first.mark_completed("r1", input_signature="sig", now_utc=NOW)
    state = read_checkpoint_state(c, 2026)
    assert state is not None and state["input_signature"] == "sig"
    assert state["final_game_ids"] == ["a", "b"]

    later = NOW + timedelta(hours=20)
    second = TrainCheckpoint(c, 2026, "key", later, final_game_ids=frozenset({"a", "c"}))
    assert not second.resumed
    assert second.reused_final_rows == 1
    assert second.get_row("a") == {"x": 1}
    assert second.get_row("b") is None and second.get_row("c") is None

    other_key = TrainCheckpoint(c, 2026, "other", later, final_game_ids=frozenset({"a"}))
    assert other_key.row_count == 0


def test_completed_rows_not_reused_when_too_old() -> None:
    c = FakeContainer()
    first = TrainCheckpoint(c, 2026, "key", NOW, final_game_ids=frozenset({"a"}))
    first.put_row("a", {"x": 1})
    first.flush()
    first.mark_completed("r1")
    state = json.loads(c.blobs["predictions-cache/v2/season-2026/train-checkpoint/state.json"])
    state["completed_utc"] = (NOW - timedelta(days=30)).isoformat()
    c.upload_blob(
        "predictions-cache/v2/season-2026/train-checkpoint/state.json", json.dumps(state).encode()
    )
    second = TrainCheckpoint(c, 2026, "key", NOW, final_game_ids=frozenset({"a"}))
    assert second.row_count == 0
    # sanity: the rows blob of the first generation is untouched and still readable
    slot = "predictions-cache/v2/season-2026/train-checkpoint"
    raw = c.blobs[f"{slot}/generations/{first.generation}/rows.pkl.gz"]
    assert pickle.loads(gzip.decompress(raw))["rows"]["a"] == {"x": 1}


# -- telemetry ---------------------------------------------------------------------


def test_model_run_duration_logs_and_flags_slow(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="gbsv_nfl.telemetry")
    assert not record_model_run_duration("model_pipeline_timer", 25.0, status="succeeded")
    assert record_model_run_duration("model_pipeline_timer", 2083.8, status="succeeded")
    assert not record_model_run_duration("model_train_timer", 2083.8, status="succeeded")
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("MODEL_RUN_DURATION: function=model_pipeline_timer") for m in messages)
    assert sum(m.startswith("MODEL_RUN_SLOW") for m in messages) == 1
