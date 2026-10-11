"""Virtual Crossing Timeline adapter using UTC and venue coordinates."""

from datetime import UTC, datetime
from typing import Any

import httpx

from gbsv_nfl.domain.models import WeatherObservation
from gbsv_nfl.logging_redact import install_log_redaction
from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

BASE_URL = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"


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
        install_log_redaction()
        self._api_key = api_key
        self._raw_store = raw_store
        self._client = client or create_resilient_instrumented_client(
            timeout=timeout_seconds,
            max_retries=3,
            follow_redirects=True,
        )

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
        ref = self._raw_store.persist("virtual_crossing", data, datetime.now(UTC))
        return ProviderResponse(response.status_code, data, {}, raw_payload_ref=ref.relative_path)


def normalize_weather_response(
    venue_id: str,
    response_data: Any,
    source_ref: str,
    *,
    ingested_at_utc: datetime | None = None,
) -> tuple[WeatherObservation, ...]:
    # Normalization occurs synchronously at ingestion. Older callers do not pass the
    # fetch time, so invocation time is recorded explicitly rather than leaving the
    # observation without availability provenance.
    ingested_at_utc = ingested_at_utc or datetime.now(UTC)
    if ingested_at_utc.utcoffset() is None:
        raise ValueError("weather ingestion timestamp must be timezone-aware")
    observations = []
    for day in response_data.get("days", []):
        for hour in day.get("hours", []):
            epoch = hour.get("datetimeEpoch")
            if epoch is None:
                continue
            observed_at_utc = datetime.fromtimestamp(epoch, tz=UTC)
            observations.append(
                WeatherObservation(
                    venue_id=venue_id,
                    observed_at_utc=observed_at_utc,
                    ingested_at_utc=ingested_at_utc.astimezone(UTC),
                    temp=hour.get("temp"),
                    wind=hour.get("windspeed"),
                    precip=hour.get("precip"),
                    conditions=hour.get("conditions"),
                    source_ref=source_ref,
                )
            )
    return tuple(observations)
