"""Container Apps batch runner: dispatch, entrypoint, selfcheck, telemetry, Bicep."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from gbsv_nfl.batch import aca_runner
from gbsv_nfl.batch.aca_runner import (
    AcaJobsClient,
    AcaJobTarget,
    BatchJobConfigError,
    batch_runner,
    dispatch_batch_job,
    resolve_job_target,
)

ROOT = Path(__file__).resolve().parents[2]
TARGET = AcaJobTarget("sub-1", "rg-1", "azcaj-model-tok12")


@pytest.fixture(autouse=True)
def _stack_b_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests exercise Stack B runs, which production only does when re-enabled
    (GBSV_NFL_STACK_B_ENABLED=true, the rollback path; ADR_RETIRE_STACK_B)."""
    monkeypatch.setenv("GBSV_NFL_STACK_B_ENABLED", "true")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "function"),
        ("", "function"),
        ("aca", "aca"),
        (" ACA ", "aca"),
        ("function", "function"),
        ("bogus", "function"),
    ],
)
def test_batch_runner_defaults_to_function(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: str
) -> None:
    if raw is None:
        monkeypatch.delenv("NFL_BATCH_RUNNER", raising=False)
    else:
        monkeypatch.setenv("NFL_BATCH_RUNNER", raw)
    assert batch_runner() == expected


def test_resolve_job_target_from_functions_platform_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "NFL_ACA_SUBSCRIPTION_ID",
        "NFL_ACA_RESOURCE_GROUP",
        "NFL_ACA_MODEL_JOB",
        "NFL_ACA_TRAIN_JOB",
        "NFL_ACA_RESOURCE_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(
        "WEBSITE_OWNER_NAME", "11111111-2222-3333-4444-555555555555+rg-1-CentralUSwebspace-Linux"
    )
    monkeypatch.setenv("WEBSITE_RESOURCE_GROUP", "rg-1")
    monkeypatch.setenv("AzureWebJobsStorage__accountName", "azsttok12")
    target = resolve_job_target("train")
    assert target == AcaJobTarget(
        "11111111-2222-3333-4444-555555555555", "rg-1", "azcaj-train-tok12"
    )
    assert target.resource_id.endswith("/providers/Microsoft.App/jobs/azcaj-train-tok12")

    monkeypatch.setenv("NFL_ACA_MODEL_JOB", "custom-model")
    assert resolve_job_target("model").job_name == "custom-model"


def test_resolve_job_target_on_flex_consumption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flex sets WEBSITE_OWNER_NAME to '+flex-<hash>-webspace' and no resource group."""
    for name in (
        "NFL_ACA_SUBSCRIPTION_ID",
        "NFL_ACA_RESOURCE_GROUP",
        "WEBSITE_RESOURCE_GROUP",
        "NFL_ACA_MODEL_JOB",
        "NFL_ACA_RESOURCE_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WEBSITE_OWNER_NAME", "+flex-99ddf98v18fee2c3d86cb4d0f3757309-webspace")
    monkeypatch.setenv("AzureWebJobsStorage__accountName", "azstw4mvyt43ca5us")
    target = resolve_job_target("model")
    assert target == AcaJobTarget(
        aca_runner.DEFAULT_SUBSCRIPTION_ID,
        aca_runner.DEFAULT_RESOURCE_GROUP,
        "azcaj-model-w4mvyt43ca5us",
    )


def test_resolve_job_target_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NFL_ACA_MODEL_JOB", "NFL_ACA_RESOURCE_TOKEN", "AzureWebJobsStorage__accountName"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(BatchJobConfigError):
        resolve_job_target("model")
    with pytest.raises(BatchJobConfigError):
        resolve_job_target("bogus")
    monkeypatch.setenv("NFL_ACA_MODEL_JOB", "j")
    monkeypatch.setenv("NFL_ACA_SUBSCRIPTION_ID", "not-a-guid")
    with pytest.raises(BatchJobConfigError):
        resolve_job_target("model")


def test_dispatch_failure_falls_back_in_process_then_alerts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import function_app as fa

    ran: list[str] = []

    def broken(kind: str, label: str) -> None:
        raise aca_runner.BatchJobConfigError("no target")

    monkeypatch.setattr(fa, "_dispatch_batch_job", broken)
    with pytest.raises(RuntimeError, match="dispatch failed"):
        fa._dispatch_or_fallback("model", "Model pipeline timer", lambda: ran.append("body"))
    assert ran == ["body"]

    def failed_previous(kind: str, label: str) -> None:
        raise aca_runner.BatchJobFailedError("previous failed")

    monkeypatch.setattr(fa, "_dispatch_batch_job", failed_previous)
    with pytest.raises(aca_runner.BatchJobFailedError):
        fa._dispatch_or_fallback("model", "Model pipeline timer", lambda: ran.append("again"))
    assert ran == ["body"]


def test_batch_preflight_reads_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NFL_ACA_SUBSCRIPTION_ID", "11111111-2222-3333-4444-555555555555")
    monkeypatch.setenv("NFL_ACA_RESOURCE_GROUP", "rg-1")
    monkeypatch.setenv("NFL_ACA_RESOURCE_TOKEN", "tok12")
    calls: list[str] = []
    client = _client([_execution("e1", "Succeeded", "2026-11-25T10:00:00Z")], calls)
    report = aca_runner.batch_preflight(client=client)
    assert report["ok"] is True
    assert report["jobs"]["model"]["latest_status"] == "Succeeded"
    assert report["jobs"]["train"]["job"] == "azcaj-train-tok12"
    assert all(call.startswith("GET") for call in calls)

    def forbidden(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={})

    denied = AcaJobsClient(lambda: "tkn", transport=httpx.MockTransport(forbidden))
    report = aca_runner.batch_preflight(client=denied)
    assert report["ok"] is False
    assert report["jobs"]["model"]["http_status"] == 403


def _client(executions: list[dict[str, Any]], calls: list[str]) -> AcaJobsClient:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        assert request.headers["Authorization"] == "Bearer tkn"
        assert request.url.params["api-version"] == aca_runner.ARM_API_VERSION
        if request.method == "GET":
            return httpx.Response(200, json={"value": executions})
        return httpx.Response(202, json={"name": "azcaj-model-tok12-new"})

    return AcaJobsClient(lambda: "tkn", transport=httpx.MockTransport(handler))


def _execution(name: str, status: str, start: str) -> dict[str, Any]:
    return {"name": name, "properties": {"status": status, "startTime": start}}


def test_dispatch_starts_and_reports_previous_status() -> None:
    calls: list[str] = []
    client = _client(
        [
            _execution("old", "Succeeded", "2026-11-25T10:00:00Z"),
            _execution("newer", "Failed", "2026-11-25T11:00:00Z"),
        ],
        calls,
    )
    result = dispatch_batch_job("model", client=client, target=TARGET)
    assert result["action"] == "started"
    assert result["execution"] == "azcaj-model-tok12-new"
    assert result["previous_status"] == "Failed"
    assert result["previous_execution"] == "newer"
    assert calls == [f"GET {TARGET.resource_id}/executions", f"POST {TARGET.resource_id}/start"]


def test_dispatch_skips_while_an_execution_is_running() -> None:
    calls: list[str] = []
    client = _client([_execution("busy", "Running", "2026-11-25T11:00:00Z")], calls)
    result = dispatch_batch_job("model", client=client, target=TARGET)
    assert result["action"] == "skipped_running"
    assert result["execution"] == "busy"
    assert all(not call.startswith("POST") for call in calls)


def test_model_timer_default_runs_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa

    monkeypatch.delenv("NFL_BATCH_RUNNER", raising=False)
    ran: list[str] = []

    def body() -> str:
        ran.append("body")
        return "ok"

    monkeypatch.setattr(fa, "run_model_pipeline_once", body)
    monkeypatch.setattr(fa, "_dispatch_batch_job", lambda *a: ran.append("aca"))
    _call_timer(fa.model_pipeline_timer)
    assert ran == ["body"]


def _call_timer(timer: Any) -> None:
    fn = getattr(timer, "_function", None)
    target = fn.get_user_function() if fn is not None else timer
    target(None)


def test_timers_dispatch_to_aca_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa

    monkeypatch.setenv("NFL_BATCH_RUNNER", "aca")
    monkeypatch.setenv("GBSV_NFL_DECOUPLED_TRAINING", "true")
    ran: list[str] = []
    monkeypatch.setattr(fa, "run_model_pipeline_once", lambda: ran.append("body"))
    monkeypatch.setattr(fa, "run_model_training_once", lambda: ran.append("train-body"))
    monkeypatch.setattr(fa, "_dispatch_batch_job", lambda kind, label: ran.append(kind))
    _call_timer(fa.model_pipeline_timer)
    _call_timer(fa.model_train_timer)
    assert ran == ["model", "train"]


def test_dispatch_raises_after_start_when_previous_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import function_app as fa

    results = iter(
        [
            {
                "action": "started",
                "previous_status": "Failed",
                "previous_execution": "x",
                "earlier_status": "Failed",
                "earlier_execution": "w",
            },
            {"action": "skipped_running", "previous_status": "Failed"},
            {"action": "started", "previous_status": "Succeeded"},
        ]
    )
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: next(results))
    with pytest.raises(aca_runner.BatchJobFailedError):
        fa._dispatch_batch_job("model", "Model pipeline timer")
    fa._dispatch_batch_job("model", "Model pipeline timer")
    fa._dispatch_batch_job("model", "Model pipeline timer")


def test_run_model_pipeline_once_lock_held_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa

    monkeypatch.setattr(fa, "open_container", lambda: object())
    monkeypatch.setattr(fa, "_acquire_model_lock", lambda *a: None)
    recorded: list[str] = []
    monkeypatch.setattr(
        fa, "record_model_run_duration", lambda name, elapsed, **kw: recorded.append(kw["status"])
    )
    assert fa.run_model_pipeline_once(runner="aca") == "lock_held"
    assert recorded == ["lock_held"]


def test_batch_job_entrypoint_runs_shared_body(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa
    from gbsv_nfl import batch_job

    calls: list[str] = []
    monkeypatch.setenv("NFL_BATCH_RUNNER", "aca")

    def body(runner: str) -> str:
        calls.append(runner)
        return "ok"

    monkeypatch.setattr(fa, "run_model_pipeline_once", body)
    monkeypatch.setattr("gbsv_nfl.telemetry.configure_telemetry", lambda: False)
    assert batch_job.main(["model"]) == 0
    assert calls == ["aca"]
    import os

    assert os.environ["NFL_BATCH_RUNNER"] == "function"

    def boom(runner: str) -> str:
        raise RuntimeError("fail")

    monkeypatch.setattr(fa, "run_model_training_once", boom)
    assert batch_job.main(["train"]) == 1
    assert batch_job.main(["nope"]) == 2


def test_selfcheck_reports_without_secret_values(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl.batch import selfcheck

    for name in selfcheck.SECRET_ENV_NAMES:
        monkeypatch.setenv(name, "super-secret-value")
    present = selfcheck._secrets_present()
    assert set(present.values()) == {True}
    assert "super-secret-value" not in json.dumps(present)

    results: dict[str, Any] = {}
    selfcheck._check(results, "bad", lambda: (_ for _ in ()).throw(RuntimeError("nope")))
    assert results["bad"]["ok"] is False
    assert "nope" in results["bad"]["error"]
    assert selfcheck.SELFCHECK_LOCK_SCOPE not in {"model-pipeline", "model-train"}


def test_telemetry_exports_all_logs_only_outside_functions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from gbsv_nfl import telemetry

    captured: list[dict[str, Any]] = []
    fake = types.ModuleType("azure.monitor.opentelemetry")
    fake.configure_azure_monitor = lambda **kw: captured.append(kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "azure.monitor.opentelemetry", fake)
    monkeypatch.setenv("APPLICATIONINSIGHTS_CONNECTION_STRING", "InstrumentationKey=x")
    monkeypatch.delenv("APPLICATIONINSIGHTS_AUTHENTICATION_STRING", raising=False)
    for flag, expect_logger in (("", True), ("true", False)):
        monkeypatch.setattr(telemetry, "_telemetry_configured", False)
        monkeypatch.setenv("GBSV_NFL_OTEL_EXPORT_ALL_LOGS", flag)
        assert telemetry.configure_telemetry() is True
        assert ("logger_name" in captured[-1]) is expect_logger
    monkeypatch.setattr(telemetry, "_telemetry_configured", False)


def test_bicep_jobs_sizes_identity_and_least_privilege() -> None:
    jobs = (ROOT / "infra/aca/jobs.bicep").read_text(encoding="utf-8")
    registry = (ROOT / "infra/aca/registry.bicep").read_text(encoding="utf-8")
    assert "kind: 'model', cpu: json('1.0'), memory: '2Gi'" in jobs
    assert "kind: 'train', cpu: json('2.0'), memory: '4Gi'" in jobs
    assert "triggerType: 'Manual'" in jobs
    assert "{ name: 'GBSV_NFL_TRAIN_BUDGET_MINUTES', value: '170' }" in jobs
    assert "b9a307c4-5aa3-4b52-ba60-2b17c136cd7b" in jobs  # Container Apps Jobs Operator
    assert "keyVaultUrl" in jobs and "secretRef: 'the-odds-api-key'" in jobs
    assert "{ name: 'NFL_BATCH_RUNNER', value: 'function' }" in jobs
    assert "name: 'Basic'" in registry and "adminUserEnabled: false" in registry
    assert "7f951dda-4ed3-4680-a7ca-43fe172d538d" in registry  # AcrPull
    pipeline = (ROOT / "azure-pipelines.yml").read_text(encoding="utf-8")
    assert "scripts/ado/deploy_batch_jobs.sh" in pipeline


class _Blobs:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)


def test_platform_failed_execution_that_completed_does_not_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ACA marked the execution Failed (BackoffLimitExceeded) but its container finished the
    body and wrote the marker naming that execution: no BatchJobFailedError. Any other case
    (no marker, another execution's marker, a failed body) still raises."""
    import function_app as fa

    store = _Blobs()
    monkeypatch.setattr(fa, "open_container", lambda: store)
    monkeypatch.setenv("CONTAINER_APP_JOB_EXECUTION_NAME", "azcaj-model-tok-ik3enlf")
    assert aca_runner.record_completion(
        store, "model", "lock_held", revision="r", finished_at_utc="2026-12-02T12:02:07Z"
    )
    failed = {
        "action": "started",
        "previous_status": "Failed",
        "previous_execution": "azcaj-model-tok-ik3enlf",
        "earlier_status": "Failed",  # two in a row: the consecutive-failure rule would page
        "earlier_execution": "azcaj-model-tok-earlier",
    }
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(failed))
    fa._dispatch_batch_job("model", "Model pipeline timer")  # suppressed: it completed

    other = dict(failed, previous_execution="azcaj-model-tok-crashed")
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(other))
    with pytest.raises(aca_runner.BatchJobFailedError):  # crash: no marker for it
        fa._dispatch_batch_job("model", "Model pipeline timer")

    store.blobs.clear()
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(failed))
    with pytest.raises(aca_runner.BatchJobFailedError):  # no marker at all
        fa._dispatch_batch_job("model", "Model pipeline timer")


def test_completion_marker_shape_and_execution_name(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Blobs()
    monkeypatch.delenv("CONTAINER_APP_JOB_EXECUTION_NAME", raising=False)
    monkeypatch.setenv("HOSTNAME", "azcaj-train-w4mvyt43ca5us-yitddxe-kslsl")
    assert aca_runner.current_execution_name() == "azcaj-train-w4mvyt43ca5us-yitddxe"
    assert aca_runner.record_completion(
        store, "refit", "succeeded", revision="abc", finished_at_utc="t"
    )
    name = "batch/executions/train/last_completed.json"  # refit runs on the train job
    assert set(store.blobs) == {
        name,
        "batch/executions/train/completed/azcaj-train-w4mvyt43ca5us-yitddxe.json",
    }
    marker = json.loads(store.blobs[name])
    assert marker["execution"] == "azcaj-train-w4mvyt43ca5us-yitddxe"
    assert aca_runner.completed_despite_failure(store, "train", marker["execution"]) == marker
    # A body that failed never counts, and outside a job nothing is written.
    failed_body = json.dumps(dict(marker, status="failed")).encode()
    store.blobs = {k: failed_body for k in store.blobs}
    assert aca_runner.completed_despite_failure(store, "train", marker["execution"]) is None
    monkeypatch.setenv("HOSTNAME", "laptop")
    assert aca_runner.current_execution_name() is None
    assert not aca_runner.record_completion(
        _Blobs(), "model", "succeeded", revision="r", finished_at_utc="t"
    )


def test_batch_job_writes_marker_only_after_the_body_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import function_app as fa
    from gbsv_nfl import batch_job
    from gbsv_nfl.storage import blob_sync

    store = _Blobs()
    monkeypatch.setattr(blob_sync, "open_container", lambda: store)
    monkeypatch.setenv("CONTAINER_APP_JOB_EXECUTION_NAME", "azcaj-model-tok-abc")
    monkeypatch.setattr(batch_job, "_configure_logging", lambda: None)
    monkeypatch.setattr(fa, "run_model_pipeline_once", lambda runner: "succeeded")
    assert batch_job.main(["model"]) == 0
    marker = json.loads(store.blobs["batch/executions/model/last_completed.json"])
    assert marker["execution"] == "azcaj-model-tok-abc" and marker["status"] == "succeeded"

    store.blobs.clear()

    def boom(runner: str) -> str:
        raise RuntimeError("body failed")

    monkeypatch.setattr(fa, "run_model_pipeline_once", boom)
    assert batch_job.main(["model"]) == 1
    assert store.blobs == {}


def test_single_model_failure_warns_two_in_a_row_pages(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One isolated failed model execution (e.g. the platform never started the container;
    the next tick recovers) only warns; two consecutive failures page. The weekly train job
    pages on its first failure."""
    import logging

    import function_app as fa

    store = _Blobs()
    monkeypatch.setattr(fa, "open_container", lambda: store)
    single = {
        "action": "started",
        "previous_status": "Failed",
        "previous_execution": "azcaj-model-tok-b",
        "earlier_status": "Succeeded",
        "earlier_execution": "azcaj-model-tok-a",
    }
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(single))
    with caplog.at_level(logging.WARNING, logger="function_app"):
        fa._dispatch_batch_job("model", "Model pipeline timer")
    assert any("BATCH_JOB_SINGLE_FAILURE" in r.getMessage() for r in caplog.records)

    twice = dict(single, earlier_status="Failed")
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(twice))
    with pytest.raises(aca_runner.BatchJobFailedError):
        fa._dispatch_batch_job("model", "Model pipeline timer")

    # The earlier one was marked Failed by the platform but completed its body: not two in a row.
    monkeypatch.setenv("CONTAINER_APP_JOB_EXECUTION_NAME", "azcaj-model-tok-a")
    assert aca_runner.record_completion(
        store, "model", "succeeded", revision="r", finished_at_utc="t"
    )
    fa._dispatch_batch_job("model", "Model pipeline timer")

    # First-ever execution failed (nothing before it): single failure, warns.
    first = dict(single, earlier_status=None, earlier_execution=None)
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(first))
    fa._dispatch_batch_job("model", "Model pipeline timer")

    # The weekly train/refit job pages on its first failure.
    train = dict(single, previous_execution="azcaj-train-tok-b")
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(train))
    with pytest.raises(aca_runner.BatchJobFailedError):
        fa._dispatch_batch_job("train", "Model train timer")


def test_dispatch_reports_the_two_newest_finished_executions() -> None:
    class Client:
        def list_executions(self, target: Any) -> list[dict[str, Any]]:
            return [
                {
                    "name": "c",
                    "properties": {"status": "Failed", "startTime": "2026-12-03T02:45:00Z"},
                },
                {
                    "name": "a",
                    "properties": {"status": "Succeeded", "startTime": "2026-12-03T02:15:00Z"},
                },
                {
                    "name": "b",
                    "properties": {"status": "Succeeded", "startTime": "2026-12-03T02:30:00Z"},
                },
            ]

        def start(self, target: Any) -> dict[str, Any]:
            return {"name": "d"}

    target = aca_runner.AcaJobTarget(
        subscription_id="s", resource_group="rg", job_name="azcaj-model-tok"
    )
    out = aca_runner.dispatch_batch_job("model", client=Client(), target=target)  # type: ignore[arg-type]
    assert out["previous_execution"] == "c" and out["previous_status"] == "Failed"
    assert out["earlier_execution"] == "b" and out["earlier_status"] == "Succeeded"


def test_newer_execution_cannot_hide_an_older_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed (platform-marked Failed), B failed, C starts and overwrites
    last_completed.json before A is checked: A's own marker still proves it completed, so B is
    an isolated failure and nothing pages."""
    import function_app as fa

    store = _Blobs()
    monkeypatch.setattr(fa, "open_container", lambda: store)
    for execution in ("azcaj-model-tok-a", "azcaj-model-tok-c"):
        monkeypatch.setenv("CONTAINER_APP_JOB_EXECUTION_NAME", execution)
        assert aca_runner.record_completion(
            store, "model", "succeeded", revision="r", finished_at_utc="t"
        )
    last = json.loads(store.blobs["batch/executions/model/last_completed.json"])
    assert last["execution"] == "azcaj-model-tok-c"  # C overwrote the shared marker
    result = {
        "action": "started",
        "previous_status": "Failed",
        "previous_execution": "azcaj-model-tok-b",
        "earlier_status": "Failed",
        "earlier_execution": "azcaj-model-tok-a",
    }
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(result))
    fa._dispatch_batch_job("model", "Model pipeline timer")  # B alone: no page
    assert aca_runner.completed_despite_failure(store, "model", "azcaj-model-tok-b") is None


def test_unknown_failure_history_never_pages(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An unreadable predecessor marker or tied start times are unknown history, not a second
    failure: no page on that tick (a broken job fails again and is evaluated afresh)."""
    import logging

    import function_app as fa

    class Broken(_Blobs):
        def download_blob(self, name: str) -> bytes | None:
            raise OSError("transient blob read failure")

    monkeypatch.setattr(fa, "open_container", lambda: Broken())
    two = {
        "action": "started",
        "previous_status": "Failed",
        "previous_execution": "azcaj-model-tok-b",
        "earlier_status": "Failed",
        "earlier_execution": "azcaj-model-tok-a",
        "history_ambiguous": False,
    }
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(two))
    with caplog.at_level(logging.WARNING, logger="function_app"):
        fa._dispatch_batch_job("model", "Model pipeline timer")
    assert any("BATCH_JOB_FAILURE_HISTORY_UNKNOWN" in r.getMessage() for r in caplog.records)
    assert aca_runner.completion_state(Broken(), "model", "x")[0] == aca_runner.MARKER_UNKNOWN

    store = _Blobs()
    monkeypatch.setattr(fa, "open_container", lambda: store)
    tied = dict(two, history_ambiguous=True)
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(tied))
    fa._dispatch_batch_job("model", "Model pipeline timer")  # ambiguous order: no page
    # Readable, both failed, unambiguous: pages.
    monkeypatch.setattr(aca_runner, "dispatch_batch_job", lambda kind: dict(two))
    with pytest.raises(aca_runner.BatchJobFailedError):
        fa._dispatch_batch_job("model", "Model pipeline timer")
    assert aca_runner.completion_state(store, "model", "x")[0] == aca_runner.MARKER_ABSENT


def test_tied_start_times_are_reported_ambiguous() -> None:
    class Client:
        def list_executions(self, target: Any) -> list[dict[str, Any]]:
            t = "2026-12-03T02:45:00Z"
            return [
                {"name": "x", "properties": {"status": "Failed", "startTime": t}},
                {"name": "y", "properties": {"status": "Failed", "startTime": t}},
            ]

        def start(self, target: Any) -> dict[str, Any]:
            return {"name": "z"}

    target = aca_runner.AcaJobTarget(
        subscription_id="s", resource_group="rg", job_name="azcaj-model-tok"
    )
    out = aca_runner.dispatch_batch_job("model", client=Client(), target=target)  # type: ignore[arg-type]
    assert out["history_ambiguous"] is True
