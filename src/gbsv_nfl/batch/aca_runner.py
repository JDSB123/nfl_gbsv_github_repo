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

import logging
import os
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
ACTIVE_STATES = frozenset({"Running", "Processing"})
TERMINAL_STATES = frozenset({"Succeeded", "Failed", "Stopped", "Degraded"})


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


def resolve_job_target(kind: str) -> AcaJobTarget:
    """Job for ``kind`` from explicit settings or the Functions platform variables.

    ``WEBSITE_OWNER_NAME`` is ``<subscription>+<webspace>``; ``WEBSITE_RESOURCE_GROUP``
    is the app's group. Job names follow ``azcaj-<kind>-<resourceToken>`` where the
    token is the storage account suffix (``azst<token>``), as in ``jobs.bicep``.
    """
    if kind not in JOB_KINDS:
        raise BatchJobConfigError(f"unknown batch job kind: {kind}")
    subscription = _env("NFL_ACA_SUBSCRIPTION_ID") or _env("WEBSITE_OWNER_NAME").split("+")[0]
    resource_group = _env("NFL_ACA_RESOURCE_GROUP") or _env("WEBSITE_RESOURCE_GROUP")
    job_name = _env(f"NFL_ACA_{kind.upper()}_JOB")
    if not job_name:
        token = _env("NFL_ACA_RESOURCE_TOKEN")
        if not token:
            account = _env("AzureWebJobsStorage__accountName")
            token = account.removeprefix("azst") if account.startswith("azst") else ""
        job_name = f"azcaj-{kind}-{token}" if token else ""
    missing = [
        name
        for name, value in (
            ("subscription", subscription),
            ("resource_group", resource_group),
            ("job_name", job_name),
        )
        if not value
    ]
    if missing:
        raise BatchJobConfigError(f"cannot resolve {kind} job target: missing {missing}")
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

    Returns ``action`` (``started`` / ``skipped_running``), ``job``, ``execution``
    and the newest finished execution's ``previous_status`` / ``previous_execution``.
    """
    target = target or resolve_job_target(kind)
    client = client or AcaJobsClient()
    executions = sorted(client.list_executions(target), key=_start_time, reverse=True)
    active = [item for item in executions if _status(item) in ACTIVE_STATES]
    finished = [item for item in executions if _status(item) in TERMINAL_STATES]
    previous = finished[0] if finished else None
    result: dict[str, Any] = {
        "job": target.job_name,
        "previous_status": _status(previous) if previous else None,
        "previous_execution": previous.get("name") if previous else None,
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
