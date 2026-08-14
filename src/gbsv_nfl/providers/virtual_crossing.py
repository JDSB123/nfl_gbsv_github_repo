"""Virtual Crossing Timeline adapter using UTC and venue coordinates."""

from datetime import UTC, datetime
from typing import Any

import httpx

from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.storage.raw import RawObjectStore

BASE_URL = (
    "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"
)


class VirtualCrossing:
    def __init__(
        self,
        api_key: str,
        raw_store: RawObjectStore,
        *,
        client: httpx.Client | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        if not api_key:
            raise ValueError("Virtual Crossing API key is not configured")
        self._api_key = api_key
        self._raw_store = raw_store
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def fetch_hourly(
        self, latitude: float, longitude: float, start_utc: datetime, end_utc: datetime
    ) -> ProviderResponse:
        if start_utc.utcoffset() is None or end_utc.utcoffset() is None:
            raise ValueError("weather request timestamps must be timezone-aware")
        if end_utc <= start_utc:
            raise ValueError("weather request end must be after start")
        location = f"{latitude},{longitude}"
        response = self._client.get(
            f"{BASE_URL}/{location}/{int(start_utc.timestamp())}/{int(end_utc.timestamp())}",
            params={
                "key": self._api_key,
                "timezone": "Z",
                "unitGroup": "us",
                "include": "hours",
                "contentType": "json",
                "elements": (
                    "datetime,datetimeEpoch,temp,humidity,precip,precipprob,preciptype,"
                    "windspeed,windgust,winddir,pressure,conditions,source"
                ),
            },
        )
        response.raise_for_status()
        data: Any = response.json()
        self._raw_store.persist("virtual_crossing", data, datetime.now(UTC))
        return ProviderResponse(response.status_code, data, {})
