"""Blob-backed queue of manual pipeline run requests, drained by the model timer.

A full daily-mode run takes ~70 min. Run inside the HTTP trigger it was killed:
the front end drops the request after ~230 s, Flex then drains the instance and
stops it 60 min later (seen 2026-10-17, runs 20261017T131814Z/143124Z). The
trigger now writes a request blob; ``model_pipeline_timer`` executes it.

Layout (container gbsv-nfl-data):
    pipeline-requests/v1/pending/<request_id>.json   immutable request
    pipeline-requests/v1/status/<request_id>.json    queued/running/completed/failed/expired

A request with any status other than ``queued`` is never re-run, so a run killed
mid-flight cannot loop. A train that spends its budget (``TrainDeferred``) or a
transient artifact-publication failure can explicitly requeue with bounded attempts.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.canonical.clock import ensure_utc
from gbsv_nfl.logging_redact import redact_any

logger = logging.getLogger(__name__)

PREFIX = "pipeline-requests/v1/"
PENDING = PREFIX + "pending/"
STATUS = PREFIX + "status/"
REQUEST_TTL = timedelta(hours=24)
# Longer than host.json functionTimeout (2 h): a request still "running" after this
# died with its worker (timeout, recycle or deploy) and never wrote a final status.
STALE_RUNNING_AFTER = timedelta(hours=2, minutes=15)
MAX_RECLAIMS = 2
VALID_MODES = frozenset({"train", "predict"})


def _list(container: Any, prefix: str) -> list[str]:
    client = getattr(container, "container_client", None)
    if client is not None and hasattr(client, "list_blobs"):
        return sorted(b.name for b in client.list_blobs(name_starts_with=prefix))
    return sorted(n for n in container.list_blobs() if n.startswith(prefix))


def _read(container: Any, name: str) -> dict[str, Any] | None:
    raw = container.download_blob(name)
    if raw is None:
        return None
    data: dict[str, Any] = json.loads(raw)
    return data


def write_status(container: Any, request_id: str, state: str, **extra: Any) -> dict[str, Any]:
    body = {
        "request_id": request_id,
        "state": state,
        "updated_utc": datetime.now(UTC).isoformat(),
        **redact_any(extra),
    }
    container.upload_blob(f"{STATUS}{request_id}.json", json.dumps(body, default=str).encode())
    return body


def enqueue_request(
    container: Any,
    *,
    mode: str,
    season: int,
    force: bool,
    now: datetime,
    resume: bool = False,
    window_key: str | None = None,
    idempotency_date: datetime | None = None,
    publication_retry: bool = False,
) -> dict[str, Any]:
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_MODES)}")
    now = ensure_utc(now, "now")
    request_id = f"{now:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    request: dict[str, Any] = {
        "request_id": request_id,
        "mode": mode,
        "season": season,
        "force": force,
        "requested_utc": now.isoformat(),
    }
    if resume:
        # Queued by the timer after a deferred train; skipped if a newer train lands.
        request["resume"] = True
    if window_key is not None:
        request["window_key"] = window_key
        idempotency = ensure_utc(idempotency_date or now, "idempotency_date")
        request["idempotency_date_utc"] = idempotency.isoformat()
    if publication_retry:
        request["publication_retry"] = True
    container.upload_blob(f"{PENDING}{request_id}.json", json.dumps(request).encode())
    write_status(container, request_id, "queued")
    logger.info("PIPELINE_REQUEST_QUEUED: id=%s mode=%s season=%d", request_id, mode, season)
    return request


def get_request_status(container: Any, request_id: str) -> dict[str, Any] | None:
    if not request_id or "/" in request_id:
        return None
    return _read(container, f"{STATUS}{request_id}.json")


def has_queued_request(
    container: Any, *, mode: str, season: int, window_key: str | None = None
) -> bool:
    """True when a request for ``mode``/``season`` is still waiting in the queue."""
    for name in _list(container, PENDING):
        request_id = name.removeprefix(PENDING).removesuffix(".json")
        status = get_request_status(container, request_id)
        if status is not None and status.get("state") != "queued":
            continue
        request = _read(container, name)
        if (
            request
            and request.get("mode") == mode
            and int(request.get("season", 0)) == season
            and (window_key is None or request.get("window_key") == window_key)
        ):
            return True
    return False


def _stale_running(status: dict[str, Any], now: datetime) -> bool:
    if status.get("state") != "running":
        return False
    try:
        started = datetime.fromisoformat(str(status.get("started_utc")))
    except ValueError:
        return False
    return now - started > STALE_RUNNING_AFTER


def reject_queued_requests(container: Any, *, reason: str) -> list[str]:
    """Mark every still-queued request ``rejected`` (with ``reason``) so its status
    route stops reporting ``queued`` for a run that will never happen. Returns the ids."""
    rejected: list[str] = []
    for name in _list(container, PENDING):
        request_id = name.removeprefix(PENDING).removesuffix(".json")
        status = get_request_status(container, request_id)
        if status is not None and status.get("state") != "queued":
            continue
        write_status(container, request_id, "rejected", reason=reason)
        rejected.append(request_id)
    return rejected


def claim_next_request(
    container: Any, now: datetime, *, modes: frozenset[str] | None = None
) -> dict[str, Any] | None:
    """Oldest queued request, marked ``running``. Requests past the TTL expire.

    ``modes`` restricts the claim to those request modes (e.g. the scoring timer
    claims only ``predict`` requests; ``model_train_timer`` claims ``train``).
    """
    for name in _list(container, PENDING):
        request_id = name.removeprefix(PENDING).removesuffix(".json")
        if modes is not None:
            peek = _read(container, name)
            if peek is None or str(peek.get("mode")) not in modes:
                continue
        status = get_request_status(container, request_id)
        reclaims = int((status or {}).get("reclaims", 0))
        if status is not None and status.get("state") != "queued":
            if not _stale_running(status, now):
                continue
            if reclaims >= MAX_RECLAIMS:
                write_status(
                    container, request_id, "failed", reason="worker died while running",
                    reclaims=reclaims,
                )
                logger.error("PIPELINE_REQUEST_ABANDONED: id=%s reclaims=%d", request_id, reclaims)
                continue
            reclaims += 1
            logger.warning(
                "PIPELINE_REQUEST_RECLAIMED: id=%s stuck running since %s (reclaim %d)",
                request_id,
                status.get("started_utc"),
                reclaims,
            )
        request = _read(container, name)
        if request is None:
            continue
        requested = datetime.fromisoformat(request["requested_utc"])
        if now - requested > REQUEST_TTL:
            write_status(container, request_id, "expired")
            continue
        extra: dict[str, Any] = {"reclaims": reclaims} if reclaims else {}
        write_status(container, request_id, "running", started_utc=now.isoformat(), **extra)
        # Carry prior retry metadata in memory; the immutable request remains intact.
        return {
            **request,
            "_publication_attempt": int((status or {}).get("publication_attempts", 0)),
        }
    return None
