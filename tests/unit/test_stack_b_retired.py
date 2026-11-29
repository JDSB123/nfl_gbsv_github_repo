"""Stack B is off unless GBSV_NFL_STACK_B_ENABLED is set (ADR_RETIRE_STACK_B)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import azure.functions as func
import pytest

import function_app
from gbsv_nfl.pipeline import run_requests as rr
from gbsv_nfl.pipeline import timers
from gbsv_nfl.pipeline.kickoff_windows import PREGAME_BOARD_LEAD_TIME_MINUTES
from gbsv_nfl.pipeline.training_schedule import STACK_B_ENV, stack_b_enabled

NOW = datetime(2026, 10, 19, 16, 0, tzinfo=UTC)


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def list_blobs(self) -> list[str]:
        return list(self.blobs)


def _http(method: str, route: str, params: dict[str, str]) -> func.HttpRequest:
    return func.HttpRequest(
        method=method, url=f"https://localhost/{route}", body=b"", params=params
    )


def _call_timer(timer: Any) -> None:
    fn = getattr(timer, "_function", None)
    target = fn.get_user_function() if fn is not None else timer
    target(None)


@pytest.fixture(autouse=True)
def _stack_b_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(STACK_B_ENV, raising=False)


@pytest.mark.parametrize(
    ("raw", "enabled"),
    [
        (None, False),
        ("", False),
        ("false", False),
        ("0", False),
        ("true", True),
        ("1", True),
        ("YES", True),
        ("on", True),
    ],
)
def test_stack_b_is_off_unless_explicitly_enabled(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, enabled: bool
) -> None:
    if raw is not None:
        monkeypatch.setenv(STACK_B_ENV, raw)
    assert stack_b_enabled() is enabled


def _disabled_tick(
    *,
    pregame: bool,
    stale_board: bool = False,
    board_missing: bool = False,
    refresh_error: bool = False,
    container: FakeContainer | None = None,
) -> tuple[dict[str, Any], dict[str, MagicMock]]:
    c = container or FakeContainer()
    windows = [
        SimpleNamespace(
            game_ids=["g"], kickoff_utc=NOW + timedelta(minutes=80), window_key="kickoff:g"
        )
    ]

    def detect(*_a: Any, lead_time_minutes: int = 90, **_k: Any) -> list[Any]:
        if not pregame:
            return []
        return windows if lead_time_minutes in {PREGAME_BOARD_LEAD_TIME_MINUTES, 90} else []

    refresh = MagicMock(
        side_effect=RuntimeError("TEST_ONLY board build failed") if refresh_error else None,
        return_value={"status": "ok"},
    )
    mocks = {
        name: MagicMock(return_value=value)
        for name, value in {
            "run_model_pipeline_with_idempotency": {"status": "executed"},
            "_queue_train_if_artifact_stale": None,
            "_run_refresh_slot": None,
            "_queue_postgame_train": None,
            "_run_queued_manual_request": None,
        }.items()
    }
    mocks["_refresh_prediction_board_lean"] = refresh
    age = None if board_missing else (10 * 3600.0 if stale_board else 60.0)
    with (
        patch.object(timers, "RawObjectStore"),
        patch.object(timers, "_hydrate_live_odds_if_needed", return_value=False),
        patch.object(timers, "detect_upcoming_kickoff_windows", side_effect=detect),
        patch.object(
            timers,
            "get_daily_pipeline_window",
            return_value=SimpleNamespace(window_key="daily:2026"),
        ),
        patch.object(timers, "_latest_board_age_seconds", return_value=age),
        patch.object(timers, "_latest_board_missing", return_value=board_missing),
        patch.multiple(timers, **mocks),
    ):
        settings = SimpleNamespace(gbsv_nfl_data_dir="/tmp/x", store_backend="sql")
        out = timers.check_and_run_model_pipeline_windows(cast(Any, settings), NOW, c)
    return out, mocks


def test_disabled_scoring_tick_refreshes_the_board_and_runs_no_stack_b_work() -> None:
    out, mocks = _disabled_tick(pregame=True)
    assert out["stack_b"] == "disabled"
    assert [w["window_type"] for w in out["windows"]] == ["pregame_board"]
    mocks["_refresh_prediction_board_lean"].assert_called_once()
    for name in (
        "run_model_pipeline_with_idempotency",
        "_queue_train_if_artifact_stale",
        "_run_refresh_slot",
        "_queue_postgame_train",
        "_run_queued_manual_request",
    ):
        mocks[name].assert_not_called()


def test_disabled_quiet_tick_still_rebuilds_a_stale_board() -> None:
    out, mocks = _disabled_tick(pregame=False, stale_board=True)
    assert [w["window_type"] for w in out["windows"]] == ["stale_board"]
    mocks["_refresh_prediction_board_lean"].assert_called_once()
    mocks["run_model_pipeline_with_idempotency"].assert_not_called()
    mocks["_run_queued_manual_request"].assert_not_called()


def test_train_timer_never_dispatches_or_trains(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NFL_BATCH_RUNNER", "aca")
    ran: list[str] = []
    monkeypatch.setattr(function_app, "_dispatch_batch_job", lambda kind, label: ran.append(kind))
    monkeypatch.setattr(function_app, "run_model_training_once", lambda: ran.append("train"))
    _call_timer(function_app.model_train_timer)
    assert ran == []
    # The model job still runs the scoring tick (board refresh and odds capture live there).
    monkeypatch.setattr(function_app, "run_model_pipeline_once", lambda: ran.append("body"))
    _call_timer(function_app.model_pipeline_timer)
    assert ran == ["model"]


def test_shared_training_entry_point_is_a_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    called = MagicMock()
    monkeypatch.setattr("gbsv_nfl.pipeline.timers.check_and_run_model_training", called)
    assert function_app.run_model_training_once(runner="aca") == "skipped"
    called.assert_not_called()


@pytest.mark.parametrize("mode", ["train", "predict"])
def test_manual_train_or_predict_is_refused_board_only_still_works(mode: str) -> None:
    c = FakeContainer()
    with patch.object(function_app, "open_container", return_value=c):
        refused = function_app.manual_pipeline_trigger(
            _http("POST", "api/pipeline/trigger", {"mode": mode, "season": "2026"})
        )
        assert refused.status_code == 409
        body = json.loads(refused.get_body())
        assert "retired" in body["error"] and STACK_B_ENV in body["hint"]
        assert not rr.has_queued_request(c, mode=mode, season=2026)  # nothing was queued
        board = MagicMock(return_value=function_app._json_response({"status": "ok"}))
        with patch.object(function_app, "_run_board_only_refresh", board):
            ok = function_app.manual_pipeline_trigger(
                _http("POST", "api/pipeline/trigger", {"board_only": "true", "season": "2026"})
            )
        assert ok.status_code == 200
        board.assert_called_once()


def test_aca_jobs_get_the_flag_from_the_deploy_and_default_off() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    bicep = (root / "infra/aca/jobs.bicep").read_text(encoding="utf-8")
    assert "param stackBEnabled string = 'false'" in bicep
    assert "{ name: 'GBSV_NFL_STACK_B_ENABLED', value: stackBEnabled }" in bicep
    script = (root / "scripts/ado/deploy_batch_jobs.sh").read_text(encoding="utf-8")
    assert 'stackBEnabled="$stack_b_enabled"' in script
    workflow = (root / ".github/workflows/deploy.yml").read_text(encoding="utf-8")
    assert "GBSV_NFL_STACK_B_ENABLED: ${{ vars.GBSV_NFL_STACK_B_ENABLED || 'false' }}" in workflow


def test_disabled_tick_rejects_queued_requests_instead_of_leaving_them_queued() -> None:
    c = FakeContainer()
    ids = [
        rr.enqueue_request(c, mode=mode, season=2026, force=False, now=NOW)["request_id"]
        for mode in ("predict", "train")
    ]
    _disabled_tick(pregame=False, container=c)
    for request_id in ids:
        status = rr.get_request_status(c, request_id)
        assert status is not None and status["state"] == "rejected"
        assert "Stack B retired" in status["reason"]


def test_disabled_tick_rebuilds_a_missing_board() -> None:
    out, mocks = _disabled_tick(pregame=False, board_missing=True)
    assert [w["window_type"] for w in out["windows"]] == ["stale_board"]
    assert mocks["_refresh_prediction_board_lean"].call_args.kwargs["reason"] == "missing_board"


def test_a_failed_board_refresh_fails_the_disabled_tick() -> None:
    with pytest.raises(RuntimeError, match="board refresh failed: pregame_board"):
        _disabled_tick(pregame=True, refresh_error=True)


def test_trigger_refuses_train_before_checking_storage() -> None:
    with patch.object(function_app, "open_container", return_value=None):
        resp = function_app.manual_pipeline_trigger(
            _http("POST", "api/pipeline/trigger", {"mode": "train", "season": "2026"})
        )
    assert resp.status_code == 409


def test_latest_board_missing_only_when_storage_confirms() -> None:
    class Blob:
        def __init__(self, exists: bool | None) -> None:
            self._exists = exists

        def exists(self) -> bool:
            if self._exists is None:
                raise ConnectionError("TEST_ONLY transient")
            return self._exists

    class Container:
        def __init__(self, exists: bool | None) -> None:
            self.blob = Blob(exists)

        def get_blob_client(self, _name: str) -> Blob:
            return self.blob

    assert timers._latest_board_missing(Container(False)) is True
    assert timers._latest_board_missing(Container(True)) is False
    assert timers._latest_board_missing(Container(None)) is False
    assert timers._latest_board_missing(None) is False
