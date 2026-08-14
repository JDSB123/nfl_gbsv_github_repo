from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from gbsv_nfl.providers.virtual_crossing import BASE_URL, VirtualCrossing
from gbsv_nfl.storage.raw import RawObjectStore


def test_weather_adapter_requires_key_and_ordered_aware_times(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not configured"):
        VirtualCrossing("", RawObjectStore(tmp_path))
    adapter = VirtualCrossing("test-only-key", RawObjectStore(tmp_path))
    with pytest.raises(ValueError, match="timezone-aware"):
        adapter.fetch_hourly(1, 2, datetime(2026, 1, 1), datetime(2026, 1, 2))
    instant = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="after start"):
        adapter.fetch_hourly(1, 2, instant, instant)


@respx.mock
def test_weather_request_uses_timeline_utc_and_persists_raw(tmp_path: Path) -> None:
    start = datetime(2026, 9, 11, tzinfo=UTC)
    end = datetime(2026, 9, 11, 3, tzinfo=UTC)
    request_url = (
        f"{BASE_URL}/39.9,-75.2/{int(start.timestamp())}/{int(end.timestamp())}"
    )
    route = respx.get(request_url).mock(
        return_value=httpx.Response(200, json={"timezone": "UTC", "days": []})
    )
    response = VirtualCrossing("test-only-key", RawObjectStore(tmp_path)).fetch_hourly(
        39.9, -75.2, start, end
    )
    assert response.status_code == 200
    assert route.calls.last.request.url.params["timezone"] == "Z"
    assert list((tmp_path / "raw" / "provider=virtual_crossing").rglob("*.json.gz"))