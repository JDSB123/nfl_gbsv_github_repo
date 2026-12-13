"""Small per-season aggregate cache: process memory, then blob, then provider fetch.

Aggregates are derived stats (team-game / QB-week summaries), never raw payloads, model
weights or secrets. Completed seasons are reused indefinitely; the current season
refreshes after ``ttl_seconds``. Blob errors never fail the caller.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

BLOB_PREFIX = "cache/stats_joint"
_MEMORY: dict[str, tuple[datetime, Any]] = {}


def _container() -> Any:
    try:
        from gbsv_nfl.storage.blob_sync import open_container

        return open_container()
    except Exception as error:  # blob is an optimisation only
        logger.debug("aggregate cache: no blob container: %s", error)
        return None


def _fresh(stamp: datetime, final: bool, now: datetime, ttl_seconds: float) -> bool:
    if final:
        return True
    return (now - stamp).total_seconds() < ttl_seconds


def cached_aggregate(
    name: str,
    season: int | None,
    build: Callable[[], Any],
    *,
    ttl_seconds: float = 6 * 3600,
    use_blob: bool = True,
    final: bool | None = None,
) -> Any:
    """Return a JSON-serialisable aggregate for ``name``/``season``.

    ``final`` marks data that can no longer change (default: ``season`` is a completed
    season). Non-final aggregates refresh after ``ttl_seconds``.
    """
    key = f"{name}_{season if season is not None else 'all'}"
    now = datetime.now(UTC)
    if final is None:
        final = season is not None and season < now.year - (0 if now.month >= 8 else 1)
    hit = _MEMORY.get(key)
    if hit is not None and _fresh(hit[0], final, now, ttl_seconds):
        return hit[1]
    container = _container() if use_blob else None
    blob_name = f"{BLOB_PREFIX}/{key}.json.gz"
    if container is not None:
        try:
            raw = container.download_blob(blob_name)
            if raw:
                doc = json.loads(gzip.decompress(raw))
                stamp = datetime.fromisoformat(doc["built_at"])
                if _fresh(stamp, final, now, ttl_seconds):
                    _MEMORY[key] = (stamp, doc["data"])
                    return doc["data"]
        except Exception as error:
            logger.warning("aggregate cache read failed for %s: %s", key, error)
    data = build()
    _MEMORY[key] = (now, data)
    if container is not None:
        try:
            payload = json.dumps({"built_at": now.isoformat(), "data": data}).encode()
            container.upload_blob(blob_name, gzip.compress(payload, mtime=0))
        except Exception as error:
            logger.warning("aggregate cache write failed for %s: %s", key, error)
    return data


def aggregate_built_at(name: str, season: int | None) -> datetime | None:
    """Timestamp of the aggregate actually loaded by this process (not provider publish time)."""
    key = f"{name}_{season if season is not None else 'all'}"
    hit = _MEMORY.get(key)
    return None if hit is None else hit[0]


def clear_memory_cache() -> None:
    _MEMORY.clear()
