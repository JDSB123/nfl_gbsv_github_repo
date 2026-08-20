"""The Odds API v4 adapter with quota-aware, evidence-first capability probing."""

from datetime import UTC, datetime
from typing import Any

import httpx

from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.storage.raw import RawObjectStore, RawPayloadRef

BASE_URL = "https://api.the-odds-api.com/v4"
NFL_SPORT_KEY = "americanfootball_nfl"
QUOTA_HEADERS = ("x-requests-remaining", "x-requests-used", "x-requests-last")

# These names are documented by the official market catalog. Actual NFL/book
# availability must come from the event-markets endpoint and odds responses.
DOCUMENTED_MARKET_KEYS: dict[str, tuple[str, ...]] = {
    "1Q": ("spreads_q1", "totals_q1", "h2h_q1", "team_totals_q1"),
    "1H": ("spreads_h1", "totals_h1", "h2h_h1", "team_totals_h1"),
    "FG": ("spreads", "totals", "h2h", "team_totals"),
}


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

    def _get(self, path: str, **params: str) -> tuple[ProviderResponse, RawPayloadRef]:
        response = self._client.get(
            f"{BASE_URL}/{path.lstrip('/')}", params={**params, "apiKey": self._api_key}
        )
        response.raise_for_status()
        data = response.json()
        ingested_at = datetime.now(UTC)
        reference = self._raw_store.persist("the_odds_api", data, ingested_at)
        quota = {name: response.headers[name] for name in QUOTA_HEADERS if name in response.headers}
        return (
            ProviderResponse(response.status_code, data, quota, reference.relative_path),
            reference,
        )

    def healthcheck(self) -> ProviderResponse:
        response, _ = self._get("sports", all="true")
        return response

    def capabilities(self) -> dict[str, Any]:
        return {
            "sport_key": NFL_SPORT_KEY,
            "documented_market_keys": DOCUMENTED_MARKET_KEYS,
            "actual_availability": "requires live event-markets and odds responses",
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
