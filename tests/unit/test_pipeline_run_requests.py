"""Manual /api/pipeline/trigger runs are queued in blob and drained by the timer."""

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

NOW = datetime(2026, 10, 19, 16, 0, tzinfo=UTC)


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


def _state(c: FakeContainer, request_id: str) -> str:
    status = rr.get_request_status(c, request_id)
    assert status is not None
    return str(status["state"])


def test_enqueue_writes_request_and_queued_status() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    rid = req["request_id"]
    assert f"{rr.PENDING}{rid}.json" in c.blobs
    assert _state(c, rid) == "queued"
    with pytest.raises(ValueError):
        rr.enqueue_request(c, mode="board", season=2026, force=False, now=NOW)


def test_claim_is_fifo_and_never_reruns() -> None:
    c = FakeContainer()
    first = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    second = rr.enqueue_request(
        c, mode="predict", season=2026, force=False, now=NOW + timedelta(seconds=1)
    )
    claimed = rr.claim_next_request(c, NOW)
    assert claimed is not None and claimed["request_id"] == first["request_id"]
    assert _state(c, first["request_id"]) == "running"
    # A 'running' request (e.g. instance killed mid-run) is not claimed again.
    claimed2 = rr.claim_next_request(c, NOW)
    assert claimed2 is not None and claimed2["request_id"] == second["request_id"]
    assert rr.claim_next_request(c, NOW) is None


def test_old_requests_expire() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    assert rr.claim_next_request(c, NOW + rr.REQUEST_TTL + timedelta(minutes=1)) is None
    assert _state(c, req["request_id"]) == "expired"


def test_status_rejects_path_ids() -> None:
    assert rr.get_request_status(FakeContainer(), "../x") is None


def _tick(
    c: FakeContainer,
    *,
    pregame: bool = False,
    run: MagicMock | None = None,
    now: datetime = NOW,
) -> tuple[dict[str, Any], MagicMock, MagicMock]:
    settings = SimpleNamespace(gbsv_nfl_data_dir="/tmp/x", store_backend="sql")
    run = run or MagicMock(
        return_value={
            "status": "executed",
            "run_id": "r1",
            "result": {},
            "publication_status": "success",
            "upload_status": {"status": "success"},
        }
    )
    upload = MagicMock(return_value={"status": "success"})
    windows = [SimpleNamespace(game_ids=["g"], kickoff_utc=NOW + timedelta(hours=4))]

    def detect(*_a: Any, lead_time_minutes: int = 90, **_k: Any) -> list[Any]:
        return windows if pregame and lead_time_minutes == PREGAME_BOARD_LEAD_TIME_MINUTES else []

    with (
        patch.object(timers, "RawObjectStore"),
        patch.object(timers, "_hydrate_live_odds_if_needed", return_value=False),
        patch.object(timers, "detect_upcoming_kickoff_windows", side_effect=detect),
        patch.object(timers, "get_daily_pipeline_window", return_value=None),
        patch.object(timers, "_latest_board_age_seconds", return_value=60.0),
        patch.object(timers, "_refresh_prediction_board_lean", return_value={"status": "ok"}),
        patch.object(timers, "run_model_pipeline_with_idempotency", run),
        patch.object(timers, "_upload_pipeline_artifacts_after_execution", upload),
    ):
        out = timers.check_and_run_model_pipeline_windows(cast(Any, settings), now, c)
    return out, run, upload


def test_quiet_tick_runs_queued_train_request(monkeypatch: pytest.MonkeyPatch) -> None:
    # Legacy coupled mode: the scoring timer drains train requests itself.
    monkeypatch.setenv("GBSV_NFL_DECOUPLED_TRAINING", "false")
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    out, run, upload = _tick(c)
    run.assert_called_once()
    assert run.call_args.kwargs["window_key"].startswith("daily:manual:2026:")
    upload.assert_not_called()  # the shared runner already completed publication
    assert out["windows"][-1]["window_type"] == "manual_request"
    status = rr.get_request_status(c, req["request_id"])
    assert status is not None and status["state"] == "completed"
    assert status["run_id"] == "r1"
    assert status["upload_status"]["status"] == "success"


def test_request_waits_during_pregame_window() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    _out, run, _upload = _tick(c, pregame=True)
    run.assert_not_called()
    assert _state(c, req["request_id"]) == "queued"


def test_request_waits_when_daily_window_is_near() -> None:
    c = FakeContainer()
    # Monday 01:30Z: the 02:30-03:30Z daily window opens within the 2h guard.
    soon = datetime(2026, 10, 19, 1, 30, tzinfo=UTC)
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=soon)
    _out, run, _upload = _tick(c, now=soon)
    run.assert_not_called()
    assert _state(c, req["request_id"]) == "queued"


def test_failed_run_is_recorded_and_not_retried() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="predict", season=2026, force=False, now=NOW)
    _out, run, _ = _tick(c, run=MagicMock(side_effect=RuntimeError("boom")))
    assert run.call_args.kwargs["window_key"].startswith("manual-predict:2026:")
    assert _state(c, req["request_id"]) == "failed"
    _out, run2, _ = _tick(c)
    run2.assert_not_called()


def _http(method: str, route: str, params: dict[str, str]) -> func.HttpRequest:
    return func.HttpRequest(
        method=method, url=f"https://localhost/{route}", body=b"", params=params
    )


def test_http_trigger_queues_by_default_and_status_route() -> None:
    c = FakeContainer()
    run = MagicMock()
    with (
        patch.object(function_app, "open_container", return_value=c),
        patch("gbsv_nfl.pipeline.timers.run_model_pipeline_with_idempotency", run),
    ):
        resp = function_app.manual_pipeline_trigger(
            _http("POST", "api/pipeline/trigger", {"mode": "train", "season": "2026"})
        )
        assert resp.status_code == 202
        body = json.loads(resp.get_body())
        assert body["status"] == "queued"
        run.assert_not_called()

        status = function_app.pipeline_request_status(
            _http("GET", "api/pipeline/request", {"id": body["request_id"]})
        )
        assert status.status_code == 200
        assert json.loads(status.get_body())["state"] == "queued"
        missing = function_app.pipeline_request_status(
            _http("GET", "api/pipeline/request", {"id": "nope"})
        )
        assert missing.status_code == 404


def test_stale_running_request_is_reclaimed_then_abandoned() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW, resume=True)
    rid = req["request_id"]
    assert rr.claim_next_request(c, NOW) is not None
    # Still within the function timeout: not reclaimed.
    assert rr.claim_next_request(c, NOW + timedelta(hours=2)) is None
    later = NOW + timedelta(hours=2, minutes=30)
    claimed = rr.claim_next_request(c, later)
    assert claimed is not None and claimed["request_id"] == rid
    status = rr.get_request_status(c, rid)
    assert status is not None and status["reclaims"] == 1 and status["state"] == "running"
    assert rr.claim_next_request(c, later + timedelta(hours=2, minutes=30)) is not None
    assert rr.claim_next_request(c, later + timedelta(hours=5)) is None
    assert _state(c, rid) == "failed"


def test_decoupled_scoring_tick_leaves_train_request_for_train_timer() -> None:
    c = FakeContainer()
    req = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    _out, run, _upload = _tick(c)
    run.assert_not_called()
    assert _state(c, req["request_id"]) == "queued"


def test_decoupled_scoring_tick_still_runs_predict_requests() -> None:
    c = FakeContainer()
    rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    predict = rr.enqueue_request(
        c, mode="predict", season=2026, force=False, now=NOW + timedelta(seconds=1)
    )
    _out, run, _upload = _tick(c)
    run.assert_called_once()
    assert run.call_args.kwargs["window_key"].startswith("manual-predict:2026:")
    assert _state(c, predict["request_id"]) == "completed"


def test_claim_next_request_mode_filter() -> None:
    c = FakeContainer()
    train = rr.enqueue_request(c, mode="train", season=2026, force=False, now=NOW)
    assert rr.claim_next_request(c, NOW, modes=frozenset({"predict"})) is None
    assert _state(c, train["request_id"]) == "queued"
    claimed = rr.claim_next_request(c, NOW, modes=frozenset({"train"}))
    assert claimed is not None and claimed["request_id"] == train["request_id"]
