"""Visual Crossing disk cache and 429 stale fallback."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from gbsv_nfl.providers.virtual_crossing import VirtualCrossing
from gbsv_nfl.storage.raw import RawObjectStore


class _SeqTransport(httpx.BaseTransport):
    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if not self._responses:
            raise RuntimeError("no more responses")
        response = self._responses.pop(0)
        response.request = request
        return response


def test_fetch_hourly_uses_disk_cache(tmp_path: Path) -> None:
    store = RawObjectStore(tmp_path)
    transport = _SeqTransport(
        [
            httpx.Response(
                200,
                json={"days": [{"hours": [{"datetimeEpoch": 1_700_000_000, "temp": 72}]}]},
            )
        ]
    )
    client = httpx.Client(transport=transport)
    vc = VirtualCrossing("test-key", store, client=client, cache_ttl=timedelta(hours=6))
    start = datetime(2026, 10, 12, 23, 0, tzinfo=UTC)
    end = datetime(2026, 10, 13, 4, 0, tzinfo=UTC)
    first = vc.fetch_hourly(34.0, -118.2, start, end)
    second = vc.fetch_hourly(34.0, -118.2, start, end)
    assert transport.calls == 1
    assert first.data == second.data
    assert second.quota.get("cache") == "hit"


def test_fetch_hourly_serves_stale_cache_after_repeated_429(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gbsv_nfl.providers.virtual_crossing.time.sleep", lambda _s: None)
    store = RawObjectStore(tmp_path)
    ok = httpx.Response(
        200,
        json={"days": [{"hours": [{"datetimeEpoch": 1_700_000_000, "temp": 60}]}]},
    )
    transport = _SeqTransport([ok])
    client = httpx.Client(transport=transport)
    vc = VirtualCrossing("test-key", store, client=client, cache_ttl=timedelta(hours=6))
    start = datetime(2026, 10, 12, 23, 0, tzinfo=UTC)
    end = datetime(2026, 10, 13, 4, 0, tzinfo=UTC)
    vc.fetch_hourly(34.0, -118.2, start, end)

    transport2 = _SeqTransport(
        [httpx.Response(429, headers={"Retry-After": "0"}, text="rate") for _ in range(4)]
    )
    vc2 = VirtualCrossing(
        "test-key",
        store,
        client=httpx.Client(transport=transport2),
        cache_ttl=timedelta(seconds=0),
    )
    result = vc2.fetch_hourly(34.0, -118.2, start, end)
    assert result.quota.get("cache") == "stale"
    assert result.data["days"][0]["hours"][0]["temp"] == 60
