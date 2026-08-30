"""The Odds API v4 adapter with quota-aware, evidence-first capability probing."""

from datetime import UTC, datetime
from typing import Any

import httpx

from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.storage.raw import RawObjectStore, RawPayloadRef

BASE_URL = "https://api.the-odds-api.com/v4"
NFL_SPORT_KEY = "americanfootball_nfl"
QUOTA_HEADERS = ("x-requests-remaining", "x-requests-used", "x-requests-last")
FEATURED_MARKET_KEYS: tuple[str, ...] = ("h2h", "spreads", "totals")

# These names are documented by the official market catalog. Actual NFL/book
# availability must come from the event-markets endpoint and odds responses.
DOCUMENTED_MARKET_KEYS: dict[str, tuple[str, ...]] = {
    "1Q": ("spreads_q1", "totals_q1", "h2h_q1", "team_totals_q1"),
    "1H": ("spreads_h1", "totals_h1", "h2h_h1", "team_totals_h1"),
    "FG": ("spreads", "totals", "h2h", "team_totals"),
}


def iso_z(value: datetime) -> str:
    return value.astimezone(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def unwrap_historical_payload(payload: Any) -> Any:
    """Historical endpoints wrap observations in a timestamped snapshot envelope."""
    if isinstance(payload, dict) and "timestamp" in payload and "data" in payload:
        return payload["data"]
    return payload


class TheOddsApi:
    def __init__(
        self,
        api_key: str,
        raw_store: RawObjectStore,
        *,
        client: httpx.Client | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        if not api_key:
            raise ValueError("The Odds API key is not configured")
        self._api_key = api_key
        self._raw_store = raw_store
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def _request(
        self,
        path: str,
        *,
        expect_success: bool = True,
        persist_success: bool = True,
        **params: str,
    ) -> tuple[ProviderResponse, RawPayloadRef | None]:
        response = self._client.get(
            f"{BASE_URL}/{path.lstrip('/')}", params={**params, "apiKey": self._api_key}
        )
        quota = {name: response.headers[name] for name in QUOTA_HEADERS if name in response.headers}
        ingested_at = datetime.now(UTC)
        data: Any
        if expect_success:
            response.raise_for_status()
            data = response.json()
            reference = (
                self._raw_store.persist("the_odds_api", data, ingested_at)
                if persist_success
                else None
            )
            return (
                ProviderResponse(
                    response.status_code,
                    data,
                    quota,
                    reference.relative_path if reference else None,
                ),
                reference,
            )
        try:
            data = response.json()
        except ValueError:
            data = {"status_code": response.status_code, "body_unparsed": True}
        reference = None
        if response.status_code == 200 and persist_success:
            reference = self._raw_store.persist("the_odds_api", data, ingested_at)
        return (
            ProviderResponse(
                response.status_code,
                data,
                quota,
                reference.relative_path if reference else None,
            ),
            reference,
        )

    def _get(self, path: str, **params: str) -> tuple[ProviderResponse, RawPayloadRef]:
        response, reference = self._request(
            path, expect_success=True, persist_success=True, **params
        )
        if reference is None:
            raise RuntimeError("successful Odds API response missing raw payload ref")
        return response, reference

    def healthcheck(self) -> ProviderResponse:
        response, _ = self._get("sports", all="true")
        return response

    def capabilities(self) -> dict[str, Any]:
        return {
            "sport_key": NFL_SPORT_KEY,
            "documented_market_keys": DOCUMENTED_MARKET_KEYS,
            "featured_market_keys": FEATURED_MARKET_KEYS,
            "actual_availability": "requires live event-markets and odds responses",
            "historical_entitlement": "requires authenticated historical probe",
        }

    def list_events(self) -> ProviderResponse:
        response, _ = self._get(f"sports/{NFL_SPORT_KEY}/events", dateFormat="iso")
        return response

    def list_event_markets(self, event_id: str, *, region: str = "us") -> ProviderResponse:
        if not event_id:
            raise ValueError("event_id is required")
        response, _ = self._get(
            f"sports/{NFL_SPORT_KEY}/events/{event_id}/markets",
            regions=region,
            dateFormat="iso",
        )
        return response

    def fetch_event_odds(
        self, event_id: str, market_keys: tuple[str, ...], *, region: str = "us"
    ) -> ProviderResponse:
        allowed = {key for keys in DOCUMENTED_MARKET_KEYS.values() for key in keys}
        if not market_keys or not set(market_keys) <= allowed:
            raise ValueError("market keys must be a non-empty subset of documented scope keys")
        response, _ = self._get(
            f"sports/{NFL_SPORT_KEY}/events/{event_id}/odds",
            regions=region,
            markets=",".join(market_keys),
            oddsFormat="decimal",
            dateFormat="iso",
        )
        return response

    def probe_historical_entitlement(self, as_of_utc: datetime) -> dict[str, Any]:
        """One historical-events request; persist 200 bodies only; never print the key."""
        snapshot_time = iso_z(as_of_utc)
        response, _ = self._request(
            f"historical/sports/{NFL_SPORT_KEY}/events",
            expect_success=False,
            persist_success=True,
            date=snapshot_time,
            dateFormat="iso",
        )
        entitled = response.status_code == 200
        data = unwrap_historical_payload(response.data)
        event_count = len(data) if isinstance(data, list) else None
        if entitled:
            status = "ENTITLED"
        elif response.status_code in {401, 403}:
            status = "NOT_ENTITLED"
        else:
            status = "UNKNOWN"
        return {
            "provider": "the_odds_api",
            "probe": "historical_events",
            "requested_path": f"historical/sports/{NFL_SPORT_KEY}/events",
            "requested_as_of_utc": snapshot_time,
            "status_code": response.status_code,
            "entitlement": status,
            "event_count": event_count,
            "quota_headers_present": sorted(response.quota),
            "quota": response.quota,
            "raw_payload_ref": response.raw_payload_ref,
            "snapshot_timestamp": (
                response.data.get("timestamp") if isinstance(response.data, dict) else None
            ),
        }

    def list_historical_events(self, as_of_utc: datetime) -> ProviderResponse:
        response, _ = self._get(
            f"historical/sports/{NFL_SPORT_KEY}/events",
            date=iso_z(as_of_utc),
            dateFormat="iso",
        )
        return response

    def fetch_historical_featured_odds(
        self,
        as_of_utc: datetime,
        *,
        region: str = "us",
        markets: tuple[str, ...] = FEATURED_MARKET_KEYS,
    ) -> ProviderResponse:
        allowed = {key for keys in DOCUMENTED_MARKET_KEYS.values() for key in keys}
        if not markets or not set(markets) <= allowed:
            raise ValueError("market keys must be a non-empty subset of documented scope keys")
        response, _ = self._get(
            f"historical/sports/{NFL_SPORT_KEY}/odds",
            date=iso_z(as_of_utc),
            regions=region,
            markets=",".join(markets),
            oddsFormat="decimal",
            dateFormat="iso",
        )
        return response
