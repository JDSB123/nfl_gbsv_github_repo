"""Hourly odds capture triggers a board-only rebuild without disrupting held leases."""

from __future__ import annotations

from typing import Any

import pytest

from gbsv_nfl.concurrency.locks import LockAcquisitionError


class _Lock:
    def __init__(self, held: bool) -> None:
        self.held = held
        self.released = False

    def acquire(self, wait: bool = False, **_: Any) -> None:
        assert wait is False  # never waits on a running pipeline
        if self.held:
            raise LockAcquisitionError("held by train")

    def release(self) -> None:
        self.released = True


class _Container:
    def get_blob_client(self, name: str) -> str:
        return name


def _patch(monkeypatch: pytest.MonkeyPatch, held: bool) -> tuple[_Lock, list[str]]:
    import gbsv_nfl.concurrency.locks as locks
    import gbsv_nfl.pipeline.timers as timers

    lock = _Lock(held)
    calls: list[str] = []
    monkeypatch.setattr(locks, "DistributedLock", lambda *a, **k: lock)

    def _refresh(settings: Any, season: int, *, reason: str) -> dict[str, Any]:
        calls.append(reason)
        return {"run_id": "r1"}

    monkeypatch.setattr(timers, "_refresh_prediction_board_lean", _refresh)
    return lock, calls


def test_rebuilds_board_after_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa

    lock, calls = _patch(monkeypatch, held=False)
    result = fa._board_refresh_after_capture(object(), _Container())  # type: ignore[arg-type]
    assert calls == ["post_hourly_odds_capture"]
    assert result["run_id"] == "r1"
    assert lock.released


def test_skips_when_pipeline_lock_held(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa

    lock, calls = _patch(monkeypatch, held=True)
    result = fa._board_refresh_after_capture(object(), _Container())  # type: ignore[arg-type]
    assert result == {"status": "skipped", "reason": "lock_held"}
    assert calls == []
    assert not lock.released  # never releases a lease it does not hold


def test_refresh_failure_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa
    import gbsv_nfl.pipeline.timers as timers

    lock, _ = _patch(monkeypatch, held=False)

    def _boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("board failed")

    monkeypatch.setattr(timers, "_refresh_prediction_board_lean", _boom)
    result = fa._board_refresh_after_capture(object(), _Container())  # type: ignore[arg-type]
    assert result["status"] == "failed"
    assert lock.released
