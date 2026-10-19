"""Pipeline run status from real run manifests (local data dir, then blob).

On Flex Consumption the local data dir is ephemeral, so ``pipeline/<date>/`` is
usually absent on the worker serving the request and the endpoint used to report
``no_pipeline_runs`` while the runs were in blob storage. Read both.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.storage.blob_sync import BlobContainer

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 14


def _local_runs(data_dir: Path) -> dict[str, dict[str, Any]]:
    base = data_dir / "pipeline"
    out: dict[str, dict[str, Any]] = {}
    if not base.exists():
        return out
    for d in base.iterdir():
        f = d / "pipeline_run.json"
        if d.is_dir() and f.exists():
            try:
                out[d.name] = json.loads(f.read_text(encoding="utf-8"))
            except Exception as error:
                logger.warning("Failed to read pipeline run %s: %s", f, error)
    return out


def _blob_runs(
    container: BlobContainer, today: date, skip: set[str], lookback_days: int
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for i in range(lookback_days):
        day = (today - timedelta(days=i)).isoformat()
        if day in skip:
            continue
        try:
            raw = container.download_blob(f"pipeline/{day}/pipeline_run.json")
        except Exception as error:
            logger.warning("Failed to download pipeline run for %s: %s", day, error)
            continue
        if raw:
            try:
                out[day] = json.loads(raw)
            except ValueError as error:
                logger.warning("Bad pipeline run JSON for %s: %s", day, error)
    return out


def collect_pipeline_status(
    data_dir: Path,
    container: BlobContainer | None,
    *,
    now_utc: datetime | None = None,
    lookback_days: int = LOOKBACK_DAYS,
) -> dict[str, Any]:
    today = (now_utc or datetime.now(UTC)).date()
    runs = _local_runs(data_dir)
    sources = {"local": len(runs), "blob": 0}
    if container is not None:
        blob = _blob_runs(container, today, set(runs), lookback_days)
        sources["blob"] = len(blob)
        runs.update(blob)
    ordered = []
    for day, run in runs.items():
        if isinstance(run, dict):
            ordered.append({**run, "date_dir": day})
    ordered.sort(
        key=lambda r: (str(r.get("date_dir")), str(r.get("run_completed_utc") or "")),
        reverse=True,
    )
    if not ordered:
        return {
            "status": "no_pipeline_runs",
            "last_daily_run": None,
            "last_kickoff_run": None,
            "last_any_run": None,
            "sources": sources,
        }

    def first(prefix: str) -> dict[str, Any] | None:
        return next(
            (r for r in ordered if str(r.get("window_type") or "").startswith(prefix)), None
        )

    return {
        "status": "ok",
        "last_daily_run": first("daily"),
        "last_kickoff_run": first("kickoff"),
        "last_any_run": ordered[0],
        "total_run_dates": len(ordered),
        "sources": sources,
    }
