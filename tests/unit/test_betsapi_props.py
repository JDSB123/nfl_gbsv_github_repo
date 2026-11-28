from datetime import UTC, datetime
from pathlib import Path

import httpx

from gbsv_nfl.ingestion.betsapi_props import capture_bet365_props
from gbsv_nfl.storage.raw import RawObjectStore


def test_capture_bet365_props_persists_nfl_only(tmp_path: Path) -> None:
    now = datetime(2026, 10, 14, 18, 0, tzinfo=UTC)
    soon = int(now.timestamp()) + 3600

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["token"] == "t"
        if request.url.path == "/v1/bet365/upcoming":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"id": "1", "time": str(soon), "league": {"name": "NFL"}},
                        {"id": "2", "time": str(soon), "league": {"name": "NCAAF"}},
                    ],
                    "pager": {"page": 1, "per_page": 50, "total": 2},
                },
            )
        assert request.url.params["FI"] == "1"
        return httpx.Response(200, json={"results": [{"FI": "1", "passing": {}}]})

    client = httpx.Client(base_url="https://x", transport=httpx.MockTransport(handler))
    store = RawObjectStore(tmp_path)
    assert capture_bet365_props("t", store, now_utc=now, client=client) == 1
    files = list((tmp_path / "raw" / "provider=betsapi_bet365_prematch").rglob("*.gz"))
    assert len(files) == 1


def test_props_t24_window() -> None:
    from datetime import timedelta
    from types import SimpleNamespace

    from gbsv_nfl.ingestion.scheduled_odds import _in_props_t24_window

    now = datetime(2026, 10, 14, 18, 0, tzinfo=UTC)

    def rec(h: float) -> SimpleNamespace:
        start = now + timedelta(hours=h)
        return SimpleNamespace(game=SimpleNamespace(scheduled_start_utc=start))

    assert _in_props_t24_window([rec(24)], now)  # type: ignore[list-item]
    assert not _in_props_t24_window([rec(6), rec(48)], now)  # type: ignore[list-item]
