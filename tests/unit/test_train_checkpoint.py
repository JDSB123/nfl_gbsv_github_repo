"""Resumable train: Flex drains a long timer run and kills it 60 min later (2026-10-19).

The train spends a bounded budget per invocation, checkpoints finished rows and
targets to blob, raises TrainDeferred, and the next attempt resumes.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from test_build_dataset_game_stream import AS_OF, _fetchers, _seed

from gbsv_nfl.models.baseline import build_dataset
from gbsv_nfl.pipeline import run_requests as rr
from gbsv_nfl.pipeline import timers
from gbsv_nfl.pipeline.model_artifacts import model_code_fingerprint
from gbsv_nfl.storage.train_checkpoint import (
    MAX_TRAIN_ATTEMPTS,
    TrainBudget,
    TrainCheckpoint,
    TrainDeferred,
)

NOW = datetime(2026, 10, 19, 6, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _stack_b_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests exercise Stack B runs, which production only does when re-enabled
    (GBSV_NFL_STACK_B_ENABLED=true, the rollback path; ADR_RETIRE_STACK_B)."""
    monkeypatch.setenv("GBSV_NFL_STACK_B_ENABLED", "true")


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def list_blobs(self) -> list[str]:
        return list(self.blobs)


class CountdownBudget(TrainBudget):
    """Expires after ``allowed`` budget checks (one check per pending game read)."""

    def __init__(self, allowed: int) -> None:
        super().__init__(minutes=40)
        self.allowed = allowed

    def expired(self) -> bool:
        self.allowed -= 1
        return self.allowed < 0


def test_budget_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GBSV_NFL_TRAIN_BUDGET_MINUTES", "0")
    assert not TrainBudget.from_environment().enabled
    monkeypatch.setenv("GBSV_NFL_TRAIN_BUDGET_MINUTES", "junk")
    assert TrainBudget.from_environment().minutes == 40.0
    monkeypatch.delenv("GBSV_NFL_TRAIN_BUDGET_MINUTES")
    budget = TrainBudget.from_environment()
    assert budget.enabled and not budget.expired()
    assert TrainBudget(minutes=1, started=budget.started - 61).expired()


def test_deferred_dataset_resumes_to_the_same_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STORE_BACKEND", "sqlite")
    records = _seed(tmp_path)
    expected = build_dataset(
        tmp_path, 2026, min_season=2026, as_of_utc=AS_OF, fetchers=_fetchers(records)
    )
    container = FakeContainer()

    first = TrainCheckpoint(container, 2026, "k1", NOW)
    with pytest.raises(TrainDeferred) as deferred:
        build_dataset(
            tmp_path,
            2026,
            min_season=2026,
            as_of_utc=AS_OF,
            fetchers=_fetchers(records),
            checkpoint=first,
            budget=CountdownBudget(allowed=1),
        )
    assert deferred.value.stage == "dataset" and deferred.value.attempt == 1
    assert first.row_count == 1  # one game read before the budget ran out, then flushed

    second = TrainCheckpoint(container, 2026, "k1", NOW + timedelta(minutes=15))
    assert second.resumed and second.attempt == 2 and second.row_count == 1
    reads: list[Any] = []
    real_iter = None

    from gbsv_nfl.storage.observations import ObservationStore

    real_iter = ObservationStore.iter_between_utc

    def tracking(self: Any, *args: Any, **kwargs: Any) -> Any:
        reads.append(kwargs.get("game_ids"))
        return real_iter(self, *args, **kwargs)

    with patch.object(ObservationStore, "iter_between_utc", tracking):
        resumed = build_dataset(
            tmp_path,
            2026,
            min_season=2026,
            as_of_utc=AS_OF,
            fetchers=_fetchers(records),
            checkpoint=second,
            budget=CountdownBudget(allowed=10),
        )
    # Only the two unfinished games are read again, one query each.
    assert sorted(next(iter(ids)) for ids in reads) == ["g-b", "g-c"]
    assert all(len(ids) == 1 for ids in reads)
    assert second.row_count == 3
    assert expected.equals(resumed)


def test_checkpoint_is_not_reused_across_keys_age_or_completion() -> None:
    container = FakeContainer()
    ck = TrainCheckpoint(container, 2026, "k1", NOW)
    ck.put_row("g", {"a": 1})
    ck.flush()
    assert TrainCheckpoint(container, 2026, "k2", NOW).row_count == 0  # new code: rebuild
    ck = TrainCheckpoint(container, 2026, "k1", NOW)
    ck.put_row("g", {"a": 1})
    ck.flush()
    too_old = TrainCheckpoint(container, 2026, "k1", NOW + timedelta(hours=7))
    assert not too_old.resumed and too_old.row_count == 0
    too_old.put_row("g", {"a": 2})
    too_old.flush()
    too_old.mark_completed("r1")
    assert not TrainCheckpoint(container, 2026, "k1", NOW + timedelta(hours=7)).resumed


def test_target_checkpoint_requires_matching_data_hash() -> None:
    container = FakeContainer()
    ck = TrainCheckpoint(container, 2026, "k1", NOW)
    ck.put_target("home_win", "h1", [{"game_id": "g", "p": 0.6}], [{"fold_id": "f", "reason": "r"}])
    again = TrainCheckpoint(container, 2026, "k1", NOW)
    assert again.get_target("home_win", "h2") is None
    restored = again.get_target("home_win", "h1")
    assert restored == ([{"game_id": "g", "p": 0.6}], [{"fold_id": "f", "reason": "r"}])


def test_deferred_pipeline_writes_no_idempotency_record(tmp_path: Path) -> None:
    from gbsv_nfl.settings import Settings

    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    tracker = MagicMock()
    tracker.check_existing.return_value = None
    with (
        patch.object(timers, "IdempotencyTracker", return_value=tracker),
        patch.object(
            timers, "run_model_pipeline", side_effect=TrainDeferred("dataset", 2, "rows=10")
        ),
    ):
        result = timers.run_model_pipeline_with_idempotency(
            settings=settings,
            season=2026,
            now=NOW,
            container=MagicMock(),
            window_key="daily:2026:2026-10-19",
            force=False,
        )
    assert result["status"] == "deferred" and result["attempt"] == 2
    tracker.record_completion.assert_not_called()


def test_deferred_window_queues_a_single_resume_request() -> None:
    c = FakeContainer()
    deferred = {"status": "deferred", "attempt": 1}
    first = timers._schedule_train_resume(c, 2026, NOW, deferred)
    assert first is not None and first["resume"] is True and first["mode"] == "train"
    assert timers._schedule_train_resume(c, 2026, NOW, deferred) is None  # already queued
    assert timers._schedule_train_resume(c, 2026, NOW, {"status": "executed"}) is None
    capped = FakeContainer()
    assert (
        timers._schedule_train_resume(
            capped, 2026, NOW, {"status": "deferred", "attempt": MAX_TRAIN_ATTEMPTS}
        )
        is None
    )
    assert not capped.blobs


def _quiet_tick(c: FakeContainer, run: MagicMock) -> dict[str, Any]:
    settings = SimpleNamespace(gbsv_nfl_data_dir="/tmp/x", store_backend="sql")
    with (
        patch.object(timers, "RawObjectStore"),
        patch.object(timers, "_hydrate_live_odds_if_needed", return_value=False),
        patch.object(timers, "detect_upcoming_kickoff_windows", return_value=[]),
        patch.object(timers, "get_daily_pipeline_window", return_value=None),
        patch.object(timers, "_latest_board_age_seconds", return_value=60.0),
        patch.object(timers, "run_model_pipeline_with_idempotency", run),
        patch.object(timers, "_upload_pipeline_artifacts_after_execution", MagicMock()),
    ):
        return timers.check_and_run_model_pipeline_windows(cast(Any, settings), NOW, c)


def test_deferred_manual_request_is_requeued_then_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GBSV_NFL_DECOUPLED_TRAINING", "false")
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    rid = req["request_id"]
    _quiet_tick(c, MagicMock(return_value={"status": "deferred", "attempt": 1, "run_id": "r1"}))
    status = rr.get_request_status(c, rid)
    assert status is not None and status["state"] == "queued" and status["attempt"] == 1
    _quiet_tick(c, MagicMock(return_value={"status": "executed", "run_id": "r2", "result": {}}))
    status = rr.get_request_status(c, rid)
    assert status is not None and status["state"] == "completed" and status["run_id"] == "r2"


def test_resume_request_is_skipped_when_a_newer_train_landed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GBSV_NFL_DECOUPLED_TRAINING", "false")
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW, resume=True)
    run = MagicMock()
    manifest = {"trained_at_utc": (NOW + timedelta(minutes=30)).isoformat()}
    with (
        patch(
            "gbsv_nfl.pipeline.model_artifacts.latest_blob_manifest",
            return_value={**manifest, "model_code_fingerprint": model_code_fingerprint()},
        ),
    ):
        _quiet_tick(c, run)
    run.assert_not_called()
    status = rr.get_request_status(c, req["request_id"])
    assert status is not None and status["run_status"] == "superseded"
