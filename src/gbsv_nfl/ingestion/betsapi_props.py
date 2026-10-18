"""Capture BetsAPI bet365 prematch NFL markets (incl. player props) into raw storage.

Research history only: payloads are never model inputs. Token is never logged.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)
BASE_URL = "https://api.b365api.com"
NFL_SPORT_ID = 12
PROVIDER = "betsapi_bet365_prematch"


def capture_bet365_props(
    token: str,
    raw_store: RawObjectStore,
    *,
    now_utc: datetime | None = None,
    max_events: int = 20,
    horizon_days: int = 8,
    client: httpx.Client | None = None,
    sink: Callable[[dict[str, Any], dict[str, Any], datetime], None] | None = None,
) -> int:
    """Persist one prematch snapshot per upcoming NFL event; returns events captured."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    http = client or httpx.Client(base_url=BASE_URL, timeout=30.0)
    events: list[dict[str, Any]] = []
    try:
        page = 1
        while len(events) < max_events and page <= 5:
            response = http.get(
                "/v1/bet365/upcoming",
                params={"token": token, "sport_id": NFL_SPORT_ID, "page": page},
            )
            response.raise_for_status()
            body = response.json()
            for event in body.get("results", []) or []:
                if (event.get("league") or {}).get("name") != "NFL":
                    continue
                start = datetime.fromtimestamp(int(event.get("time", 0)), UTC)
                if now <= start <= now + timedelta(days=horizon_days):
                    events.append(event)
            pager = body.get("pager") or {}
            if page * int(pager.get("per_page", 50) or 50) >= int(pager.get("total", 0) or 0):
                break
            page += 1
        captured = 0
        for event in events[:max_events]:
            response = http.get("/v4/bet365/prematch", params={"token": token, "FI": event["id"]})
            if response.status_code != 200:
                continue
            prematch = response.json()
            raw_store.persist(PROVIDER, {"event": event, "prematch": prematch}, now)
            captured += 1
            if sink is not None:
                try:
                    sink(event, prematch, now)
                except Exception:  # shadow quotes must never break the raw capture
                    logger.warning("bet365 props sink failed for event %s", event.get("id"))
        logger.info("bet365 props captured for %d/%d events", captured, len(events))
        return captured
    finally:
        if client is None:
            http.close()
