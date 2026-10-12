"""Virtual Crossing Timeline adapter using UTC and venue coordinates."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from gbsv_nfl.domain.models import WeatherObservation
from gbsv_nfl.logging_redact import install_log_redaction
from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

logger = logging.getLogger(__name__)

BASE_URL = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"

# Disk cache avoids re-hitting the same venue/window during a pipeline run / cold start.
DEFAULT_CACHE_TTL = timedelta(hours=6)
# Extra 429 backoff beyond RetryTransport (which already retries a few times).
MAX_RATE_LIMIT_ROUNDS = 4
RATE_LIMIT_BASE_DELAY_SECONDS = 5.0
RATE_LIMIT_MAX_DELAY_SECONDS = 60.0


class VirtualCrossing:
    def __init__(
        self,
        api_key: str,
        raw_store: RawObjectStore,
        *,
        client: httpx.Client | None = None,
        timeout_seconds: float = 20.0,
        cache_ttl: timedelta = DEFAULT_CACHE_TTL,
    ) -> None:
        if not api_key:
            raise ValueError("Virtual Crossing API key is not configured")
        install_log_redaction()
        self._api_key = api_key
        self._raw_store = raw_store
        self._cache_ttl = cache_ttl
        self._cache_dir = Path(raw_store.root) / "cache" / "virtual_crossing"
        self._client = client or create_resilient_instrumented_client(
            timeout=timeout_seconds,
            max_retries=3,
            follow_redirects=True,
        )

    def _cache_path(
        self,
        latitude: float,
        longitude: float,
        start_utc: datetime,
        end_utc: datetime,
    ) -> Path:
        key = (
            f"{latitude:.4f},{longitude:.4f},"
            f"{int(start_utc.timestamp())},{int(end_utc.timestamp())}"
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self._cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(payload["cached_at_utc"])
            if datetime.now(UTC) - cached_at > self._cache_ttl:
                return None
            data = payload.get("data")
            return data if isinstance(data, dict) else None
        except Exception as error:
            logger.warning("Failed to read Visual Crossing cache %s: %s", path, error)
            return None

    def _write_cache(self, path: Path, data: dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {"cached_at_utc": datetime.now(UTC).isoformat(), "data": data},
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
        except Exception as error:
            logger.warning("Failed to write Visual Crossing cache %s: %s", path, error)

    def fetch_hourly(
        self, latitude: float, longitude: float, start_utc: datetime, end_utc: datetime
    ) -> ProviderResponse:
        if start_utc.utcoffset() is None or end_utc.utcoffset() is None:
            raise ValueError("weather request timestamps must be timezone-aware")
        if end_utc <= start_utc:
            raise ValueError("weather request end must be after start")

        cache_path = self._cache_path(latitude, longitude, start_utc, end_utc)
        cached = self._read_cache(cache_path)
        if cached is not None:
            logger.info(
                "Visual Crossing cache hit lat=%.4f lon=%.4f start=%s",
                latitude,
                longitude,
                start_utc.isoformat(),
            )
            ref = self._raw_store.persist("virtual_crossing", cached, datetime.now(UTC))
            return ProviderResponse(
                200, cached, {"cache": "hit"}, raw_payload_ref=ref.relative_path
            )

        location = f"{latitude},{longitude}"
        url = f"{BASE_URL}/{location}/{int(start_utc.timestamp())}/{int(end_utc.timestamp())}"
        params = {
            "key": self._api_key,
            "timezone": "Z",
            "unitGroup": "us",
            "include": "hours",
            "contentType": "json",
            "elements": (
                "datetime,datetimeEpoch,temp,humidity,precip,precipprob,preciptype,"
                "windspeed,windgust,winddir,pressure,conditions,source"
            ),
        }

        last_error: Exception | None = None
        for round_idx in range(MAX_RATE_LIMIT_ROUNDS):
            try:
                response = self._client.get(url, params=params)
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = float(retry_after) if retry_after else None
                    except ValueError:
                        delay = None
                    if delay is None:
                        delay = min(
                            RATE_LIMIT_MAX_DELAY_SECONDS,
                            RATE_LIMIT_BASE_DELAY_SECONDS * (2**round_idx),
                        )
                    logger.warning(
                        "Visual Crossing 429 lat=%.4f lon=%.4f round=%d/%d delay=%.1fs",
                        latitude,
                        longitude,
                        round_idx + 1,
                        MAX_RATE_LIMIT_ROUNDS,
                        delay,
                    )
                    time.sleep(delay)
                    last_error = httpx.HTTPStatusError(
                        "429 Too Many Requests",
                        request=response.request,
                        response=response,
                    )
                    continue
                response.raise_for_status()
                data: Any = response.json()
                if not isinstance(data, dict):
                    raise ValueError("Visual Crossing response must be a JSON object")
                self._write_cache(cache_path, data)
                ref = self._raw_store.persist("virtual_crossing", data, datetime.now(UTC))
                return ProviderResponse(
                    response.status_code, data, {}, raw_payload_ref=ref.relative_path
                )
            except httpx.HTTPStatusError as error:
                last_error = error
                if error.response is not None and error.response.status_code == 429:
                    continue
                raise
            except Exception as error:
                last_error = error
                raise

        # Exhausted 429 rounds: serve stale cache if present (ignore TTL).
        try:
            if cache_path.exists():
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                data = payload.get("data")
                if isinstance(data, dict):
                    logger.warning(
                        "Visual Crossing serving stale cache after repeated 429s lat=%.4f lon=%.4f",
                        latitude,
                        longitude,
                    )
                    ref = self._raw_store.persist("virtual_crossing", data, datetime.now(UTC))
                    return ProviderResponse(
                        200, data, {"cache": "stale"}, raw_payload_ref=ref.relative_path
                    )
        except Exception as error:
            logger.warning("Failed reading stale Visual Crossing cache: %s", error)

        if last_error is not None:
            raise last_error
        raise RuntimeError("Visual Crossing fetch failed without an error")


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
