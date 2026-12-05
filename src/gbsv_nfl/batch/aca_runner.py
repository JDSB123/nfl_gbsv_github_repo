"""Start NFL batch Container Apps Job executions from the Functions timers.

The Functions app keeps every timer and the API. With ``NFL_BATCH_RUNNER=aca`` the
model and train timers start a manual-trigger Container Apps Job (``infra/aca/
jobs.bicep``) instead of running the body in-process; the job runs the very same
body (``function_app.run_model_pipeline_once`` / ``run_model_training_once``) under
the same blob leases and writes the same blobs. Default ``function`` = unchanged.

ARM access uses the Function's user-assigned identity, which holds only the
built-in "Container Apps Jobs Operator" role on the two jobs.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

BATCH_RUNNER_ENV = "NFL_BATCH_RUNNER"
BATCH_RUNNERS = ("function", "aca")
ARM_ENDPOINT = "https://management.azure.com"
ARM_SCOPE = "https://management.azure.com/.default"
ARM_API_VERSION = "2024-03-01"
JOB_KINDS = ("model", "train")
# Batch kinds that run on another kind's job: the weekly shadow refit uses the train job
# (idle while Stack B is retired; jobs.bicep runs kind ``refit`` there).
JOB_OF_KIND = {"model": "model", "train": "train", "refit": "train"}
ACTIVE_STATES = frozenset({"Running", "Processing"})
TERMINAL_STATES = frozenset({"Succeeded", "Failed", "Stopped", "Degraded"})
# Written by the job container when its body returned (any of COMPLETED_STATUSES). The
# platform can mark an execution Failed although its container ran and exited 0 (seen as
# ``BackoffLimitExceeded`` ~60 s after start); the dispatcher trusts the marker only when it
# names that exact execution. A crash writes no marker, so it still alerts.
COMPLETION_BLOB = "batch/executions/{job}/last_completed.json"
# One immutable marker per execution (``completed_despite_failure`` reads it first), so a newer
# execution overwriting ``last_completed.json`` can never hide an older one's completion.
EXECUTION_MARKER_BLOB = "batch/executions/{job}/completed/{execution}.json"
COMPLETED_STATUSES = frozenset({"succeeded", "lock_held", "skipped"})
# Consecutive failed executions before the timer raises (and pages nfl-gbsv-timer-failures).
# The 15-minute model job tolerates one isolated failure (e.g. the platform never started the
# container) that the next tick recovers from; a broken job fails every tick, so it still
# pages one tick later. The weekly train/refit job pages on its first failure.
CONSECUTIVE_FAILURES_TO_ALERT: dict[str, int] = {"model": 2}


class BatchJobFailedError(RuntimeError):
    """The previous Container Apps Job execution failed (surfaced on the timer)."""


class BatchJobConfigError(RuntimeError):
    """The job target cannot be resolved from the environment."""


def batch_runner() -> str:
    """``function`` (default, in-process) or ``aca``; unknown values stay in-process."""
    raw = os.environ.get(BATCH_RUNNER_ENV, "").strip().lower()
    if not raw:
        return "function"
    if raw not in BATCH_RUNNERS:
        logger.warning(
            "%s=%r is not one of %s; using function", BATCH_RUNNER_ENV, raw, BATCH_RUNNERS
        )
        return "function"
    return raw


@dataclass(frozen=True)
class AcaJobTarget:
    subscription_id: str
    resource_group: str
    job_name: str

    @property
    def resource_id(self) -> str:
        return (
            f"/subscriptions/{self.subscription_id}/resourceGroups/{self.resource_group}"
            f"/providers/Microsoft.App/jobs/{self.job_name}"
        )


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


# Pinned live NFL stack (same values as infra/main.parameters.json and pipeline 12).
# Flex Consumption does not set WEBSITE_RESOURCE_GROUP, and its WEBSITE_OWNER_NAME is
# "+flex-<hash>-webspace" without the subscription, so the platform variables cannot
# be relied on (Azure/Azure-Functions#2593).
DEFAULT_SUBSCRIPTION_ID = "3a1a4a94-45a5-4f7c-8ada-97978221052c"
DEFAULT_RESOURCE_GROUP = "nfl_gbsv_v1.26_az_rg"
_GUID = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\Z")


def _platform_subscription() -> str:
    """Subscription from ``WEBSITE_OWNER_NAME`` (``<sub>+<webspace>``) when GUID-shaped."""
    candidate = _env("WEBSITE_OWNER_NAME").split("+", 1)[0]
    return candidate if _GUID.fullmatch(candidate) else ""


def resolve_job_target(kind: str) -> AcaJobTarget:
    """Job for ``kind``: explicit ``NFL_ACA_*`` settings, then platform variables when
    valid, then the pinned NFL stack. Job names follow ``azcaj-<kind>-<resourceToken>``
    (token = storage account suffix ``azst<token>``), as in ``infra/aca/jobs.bicep``.
    """
    if kind not in JOB_OF_KIND:
        raise BatchJobConfigError(f"unknown batch job kind: {kind}")
    kind = JOB_OF_KIND[kind]
    subscription = (
        _env("NFL_ACA_SUBSCRIPTION_ID") or _platform_subscription() or DEFAULT_SUBSCRIPTION_ID
    )
    resource_group = (
        _env("NFL_ACA_RESOURCE_GROUP") or _env("WEBSITE_RESOURCE_GROUP") or DEFAULT_RESOURCE_GROUP
    )
    job_name = _env(f"NFL_ACA_{kind.upper()}_JOB")
    if not job_name:
        token = _env("NFL_ACA_RESOURCE_TOKEN")
        if not token:
            account = _env("AzureWebJobsStorage__accountName")
            token = account.removeprefix("azst") if account.startswith("azst") else ""
        job_name = f"azcaj-{kind}-{token}" if token else ""
    if not _GUID.fullmatch(subscription):
        raise BatchJobConfigError(f"cannot resolve {kind} job target: invalid subscription")
    if not job_name:
        raise BatchJobConfigError(f"cannot resolve {kind} job target: missing job_name")
    return AcaJobTarget(subscription, resource_group, job_name)


def managed_identity_token() -> str:
    """ARM token for the Functions/jobs user-assigned identity."""
    from azure.identity import DefaultAzureCredential

    client_id = _env("AZURE_CLIENT_ID") or _env("AzureWebJobsStorage__clientId")
    credential = (
        DefaultAzureCredential(managed_identity_client_id=client_id)
        if client_id
        else DefaultAzureCredential()
    )
    return str(credential.get_token(ARM_SCOPE).token)


class AcaJobsClient:
    """Minimal ARM client: list executions and start one (no template overrides)."""

    def __init__(
        self,
        token_provider: Callable[[], str] = managed_identity_token,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._token_provider = token_provider
        self._client = httpx.Client(base_url=ARM_ENDPOINT, transport=transport, timeout=timeout_s)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token_provider()}"}

    def list_executions(self, target: AcaJobTarget) -> list[dict[str, Any]]:
        response = self._client.get(
            f"{target.resource_id}/executions",
            params={"api-version": ARM_API_VERSION},
            headers=self._headers(),
        )
        response.raise_for_status()
        value = response.json().get("value", [])
        return [item for item in value if isinstance(item, dict)]

    def start(self, target: AcaJobTarget) -> dict[str, Any]:
        response = self._client.post(
            f"{target.resource_id}/start",
            params={"api-version": ARM_API_VERSION},
            headers=self._headers(),
            json={},
        )
        response.raise_for_status()
        body = response.json() if response.content else {}
        return body if isinstance(body, dict) else {}


def _status(execution: dict[str, Any]) -> str:
    properties = execution.get("properties") or {}
    return str(properties.get("status") or "")


def _start_time(execution: dict[str, Any]) -> str:
    properties = execution.get("properties") or {}
    return str(properties.get("startTime") or "")


def dispatch_batch_job(
    kind: str,
    *,
    client: AcaJobsClient | None = None,
    target: AcaJobTarget | None = None,
) -> dict[str, Any]:
    """Start one ``kind`` execution unless one is still active.

    Returns ``action`` (``started`` / ``skipped_running``), ``job``, ``execution``,
    the newest finished execution's ``previous_status`` / ``previous_execution`` and the one
    before it (``earlier_status`` / ``earlier_execution``).
    """
    target = target or resolve_job_target(kind)
    client = client or AcaJobsClient()
    executions = sorted(client.list_executions(target), key=_start_time, reverse=True)
    active = [item for item in executions if _status(item) in ACTIVE_STATES]
    finished = [item for item in executions if _status(item) in TERMINAL_STATES]
    previous = finished[0] if finished else None
    earlier = finished[1] if len(finished) > 1 else None
    # Equal start times cannot say which came first: the failure history is ambiguous.
    ambiguous = (
        previous is not None
        and earlier is not None
        and _start_time(previous) == _start_time(earlier)
    )
    result: dict[str, Any] = {
        "job": target.job_name,
        "previous_status": _status(previous) if previous else None,
        "previous_execution": previous.get("name") if previous else None,
        "earlier_status": _status(earlier) if earlier else None,
        "earlier_execution": earlier.get("name") if earlier else None,
        "history_ambiguous": ambiguous,
    }
    if active:
        result.update(action="skipped_running", execution=active[0].get("name"))
        logger.info(
            "BATCH_JOB_SKIPPED: %s execution %s still %s",
            target.job_name,
            active[0].get("name"),
            _status(active[0]),
        )
        return result
    started = client.start(target)
    result.update(action="started", execution=started.get("name"))
    logger.info("BATCH_JOB_STARTED: %s execution=%s", target.job_name, started.get("name"))
    return result


def batch_preflight(*, client: AcaJobsClient | None = None) -> dict[str, Any]:
    """Read-only cutover check from the Functions host: runner, resolved targets, and
    a ``list executions`` call per job with the Functions identity (proves the
    Container Apps Jobs Operator grant). Never starts anything."""
    report: dict[str, Any] = {"runner": batch_runner(), "jobs": {}}
    ok = True
    for kind in JOB_KINDS:
        entry: dict[str, Any] = {}
        try:
            target = resolve_job_target(kind)
            entry.update(job=target.job_name, resource_group=target.resource_group)
            client = client or AcaJobsClient()
            executions = sorted(client.list_executions(target), key=_start_time, reverse=True)
            entry.update(
                arm_read="ok",
                executions=len(executions),
                latest_status=_status(executions[0]) if executions else None,
                active=sum(1 for item in executions if _status(item) in ACTIVE_STATES),
            )
        except Exception as error:
            ok = False
            entry.update(arm_read="failed", error=type(error).__name__)
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status is not None:
                entry["http_status"] = status
        report["jobs"][kind] = entry
    report["ok"] = ok
    return report


def current_execution_name() -> str | None:
    """This container's job execution name (Container Apps env, else the replica hostname
    ``<execution>-<suffix>``); None outside a Container Apps job."""
    name = os.environ.get("CONTAINER_APP_JOB_EXECUTION_NAME", "").strip()
    if name:
        return name
    host = os.environ.get("HOSTNAME", "").strip()
    if host.startswith("azcaj-") and host.count("-") >= 4:
        return host.rsplit("-", 1)[0]
    return None


def record_completion(
    container: Any, kind: str, status: str, *, revision: str, finished_at_utc: str
) -> bool:
    """Write the completion marker for this execution; never raises."""
    execution = current_execution_name()
    if container is None or not execution:
        logger.warning("BATCH_JOB_MARKER_SKIPPED kind=%s execution=%s", kind, execution)
        return False
    job = JOB_OF_KIND.get(kind, kind)
    body = {
        "execution": execution,
        "kind": kind,
        "status": status,
        "revision": revision,
        "finished_at_utc": finished_at_utc,
    }
    try:
        payload = json.dumps(body).encode()
        container.upload_blob(EXECUTION_MARKER_BLOB.format(job=job, execution=execution), payload)
        container.upload_blob(COMPLETION_BLOB.format(job=job), payload)
    except Exception as error:  # the marker is evidence, never a reason to fail the job
        logger.warning("BATCH_JOB_MARKER_FAILED kind=%s: %s", kind, type(error).__name__)
        return False
    return True


MARKER_COMPLETED = "completed"
MARKER_ABSENT = "absent"
MARKER_UNKNOWN = "unknown"


def completion_state(container: Any, kind: str, execution: str | None) -> tuple[str, Any]:
    """(state, marker) for one execution: ``completed`` (a marker names it with a completed
    status), ``absent`` (no marker names it; also without blob storage or an execution name,
    where no marker can exist) or ``unknown`` (a marker read failed): never guess a failure
    from a read error."""
    if container is None or not execution:
        return MARKER_ABSENT, None
    job = JOB_OF_KIND.get(kind, kind)
    # The execution's own immutable marker first; ``last_completed.json`` only covers
    # executions that finished before per-execution markers existed.
    read_error = False
    for name in (
        EXECUTION_MARKER_BLOB.format(job=job, execution=execution),
        COMPLETION_BLOB.format(job=job),
    ):
        try:
            raw = container.download_blob(name)
            data = json.loads(raw) if raw else None
        except Exception:
            read_error = True
            continue
        if (
            isinstance(data, dict)
            and data.get("execution") == execution
            and data.get("status") in COMPLETED_STATUSES
        ):
            return MARKER_COMPLETED, data
    return (MARKER_UNKNOWN if read_error else MARKER_ABSENT), None


def completed_despite_failure(container: Any, kind: str, execution: str | None) -> Any:
    """The completion marker when the execution the platform marked Failed in fact finished
    its body (marker names that exact execution); otherwise None."""
    state, marker = completion_state(container, kind, execution)
    return marker if state == MARKER_COMPLETED else None
