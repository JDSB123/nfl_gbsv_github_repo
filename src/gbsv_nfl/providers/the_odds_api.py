"""The Odds API v4 adapter with quota-aware, evidence-first capability probing."""

from datetime import UTC, datetime
from typing import Any

import httpx

from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.storage.raw import RawObjectStore, RawPayloadRef
from gbsv_nfl.telemetry import create_resilient_instrumented_client, log_quota_metric

BASE_URL = "https://api.the-odds-api.com/v4"
NFL_SPORT_KEY = "americanfootball_nfl"
QUOTA_HEADERS = ("x-requests-remaining", "x-requests-used", "x-requests-last")

# Official Odds API regions. `us2` adds additional US books; `eu` is where the
# sharpest closing line (Pinnacle) is quoted. Quota cost scales with the number
# of regions, so the production default is a deliberate configuration choice.
ALLOWED_REGIONS: frozenset[str] = frozenset({"us", "us2", "us_ex", "uk", "eu", "au"})

# Sharp and exchange bookmakers for selective high-value capture
# Pinnacle (sharp): eu region only
# Exchanges: betfair_ex_eu in eu, kalshi/polymarket/novig/prophetx in us_ex
SHARP_BOOKMAKERS: tuple[str, ...] = ("pinnacle",)
EXCHANGE_BOOKMAKERS: tuple[str, ...] = (
    "betfair_ex_eu",
    "matchbook",
    "kalshi",
    "polymarket",
    "novig",
    "prophetx",
)
MAIN_US_BOOKMAKERS: tuple[str, ...] = ("draftkings", "fanduel", "betmgm", "hardrockbet")

# Named-bookmaker batching: up to 10 bookmakers = 1 credit per market
# Prefer sharp/exchange books for CLV and consensus benchmarks
SHARP_BATCH: tuple[str, ...] = SHARP_BOOKMAKERS
EXCHANGE_BATCH: tuple[str, ...] = EXCHANGE_BOOKMAKERS[:10]  # Max 10
US_MAIN_BATCH: tuple[str, ...] = MAIN_US_BOOKMAKERS


def validate_regions(value: str) -> str:
    """Normalize and validate a comma-separated regions string against the catalog.

    Returns a cleaned, order-preserving, de-duplicated comma-joined string.
    Raises ValueError on any unknown region rather than silently spending quota
    on a request the provider will reject.
    """
    tokens = [token.strip().lower() for token in value.split(",") if token.strip()]
    if not tokens:
        raise ValueError("regions must contain at least one Odds API region")
    unknown = [token for token in tokens if token not in ALLOWED_REGIONS]
    if unknown:
        raise ValueError(
            f"unknown Odds API region(s): {', '.join(sorted(set(unknown)))}; "
            f"allowed: {', '.join(sorted(ALLOWED_REGIONS))}"
        )
    seen: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.append(token)
    return ",".join(seen)

# These names are documented by the official market catalog. Actual NFL/book
# availability must come from the event-markets endpoint and odds responses.
DOCUMENTED_MARKET_KEYS: dict[str, tuple[str, ...]] = {
    "1Q": ("spreads_q1", "totals_q1", "h2h_q1", "team_totals_q1"),
    "1H": ("spreads_h1", "totals_h1", "h2h_h1", "team_totals_h1"),
    "FG": ("spreads", "totals", "h2h", "team_totals"),
}

# Alternate lines (main + alternates together)
ALTERNATE_MARKET_KEYS: tuple[str, ...] = (
    "alternate_spreads_q1",
    "alternate_totals_q1",
    "alternate_spreads_h1",
    "alternate_totals_h1",
    "alternate_spreads",
    "alternate_totals",
)

# Player props (73 documented markets for NFL)
PLAYER_PROP_MARKET_KEYS: tuple[str, ...] = (
    "player_pass_tds",
    "player_pass_yds",
    "player_pass_completions",
    "player_pass_attempts",
    "player_pass_interceptions",
    "player_pass_longest_completion",
    "player_rush_yds",
    "player_rush_attempts",
    "player_rush_longest",
    "player_receptions",
    "player_reception_yds",
    "player_reception_longest",
    "player_1st_td",
    "player_last_td",
    "player_anytime_td",
    "player_tds_over",
    "player_tackles_assists",
    "player_sacks",
    "player_defensive_interceptions",
    "player_solo_tackles",
    "player_pats",
    "player_pass_rush_yds",
    "player_rush_reception_yds",
    "player_pass_yds_alternate",
    "player_rush_yds_alternate",
    "player_reception_yds_alternate",
    "player_receptions_alternate",
    "player_field_goals",
    "player_kicking_points",
)

# Tackle prop layers: extra books fetched by name (1 region-equivalent, ~2 credits/event).
# us2 books not covered by the region="us" props call; validated in the 2023-25 coverage
# backtest (docs/research/tackle_coverage). Named-bookmaker requests ignore ``regions``.
TACKLE_PROP_MARKET_KEYS: tuple[str, ...] = ("player_solo_tackles", "player_tackles_assists")
TACKLE_EXTRA_BOOKMAKERS: tuple[str, ...] = (
    "espnbet",
    "fliff",
    "hardrockbet",
    "ballybet",
    "betparx",
)

DOCUMENTED_REQUEST_MARKET_KEYS: tuple[str, ...] = tuple(
    key for segment in ("1Q", "1H", "FG") for key in DOCUMENTED_MARKET_KEYS[segment]
)
# Sport-level historical endpoint only accepts h2h, spreads, totals (not team_totals)
FEATURED_MARKET_KEYS: tuple[str, ...] = ("h2h", "spreads", "totals")
# Per-event markets: periods + team_totals (which requires per-event after 2023-05-03)
ADDITIONAL_MARKET_KEYS: tuple[str, ...] = (
    *[key for segment in ("1Q", "1H") for key in DOCUMENTED_MARKET_KEYS[segment]],
    "team_totals",
)
ALL_MAIN_AND_PERIOD_KEYS: tuple[str, ...] = DOCUMENTED_REQUEST_MARKET_KEYS + ALTERNATE_MARKET_KEYS


def unwrap_historical_payload(payload: Any) -> Any:
    """Historical endpoints may wrap content in {timestamp, data} envelopes."""
    if isinstance(payload, dict) and "data" in payload:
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
        self._client = client or create_resilient_instrumented_client(
            timeout=timeout_seconds,
            max_retries=3,
            follow_redirects=True,
        )

    def _get(self, path: str, **params: str) -> tuple[ProviderResponse, RawPayloadRef]:
        response = self._client.get(
            f"{BASE_URL}/{path.lstrip('/')}", params={**params, "apiKey": self._api_key}
        )
        response.raise_for_status()
        data = response.json()
        ingested_at = datetime.now(UTC)
        reference = self._raw_store.persist("the_odds_api", data, ingested_at)
        quota = {name: response.headers[name] for name in QUOTA_HEADERS if name in response.headers}
        
        # Log quota metrics for monitoring
        log_quota_metric("the_odds_api", response.headers)
        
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
        requested = set(market_keys)
        documented_only = requested <= set(DOCUMENTED_REQUEST_MARKET_KEYS)
        props_only = requested <= set(PLAYER_PROP_MARKET_KEYS)
        if not market_keys or not (documented_only or props_only):
            raise ValueError(
                "market keys must be a non-empty subset of documented scope keys "
                "or of player prop keys"
            )
        response, _ = self._get(
            f"sports/{NFL_SPORT_KEY}/events/{event_id}/odds",
            regions=region,
            markets=",".join(market_keys),
            oddsFormat="decimal",
            dateFormat="iso",
        )
        return response

    def fetch_event_odds_with_bookmakers(
        self,
        event_id: str,
        market_keys: tuple[str, ...],
        bookmakers: tuple[str, ...],
        *,
        region: str = "us",
    ) -> ProviderResponse:
        """Fetch event odds for specific bookmakers to minimize credit usage.
        
        Named bookmaker requests count as 1 credit when up to 10 bookmakers are requested.
        This is more efficient than region-wide requests for selective sharp book capture.
        """
        if not bookmakers or len(bookmakers) > 10:
            raise ValueError("bookmakers must contain 1-10 bookmaker keys")
        if not market_keys:
            raise ValueError("market_keys must not be empty")
        
        response, _ = self._get(
            f"sports/{NFL_SPORT_KEY}/events/{event_id}/odds",
            regions=region,
            markets=",".join(market_keys),
            bookmakers=",".join(bookmakers),
            oddsFormat="decimal",
            dateFormat="iso",
        )
        return response

    def fetch_sport_odds(
        self,
        market_keys: tuple[str, ...],
        *,
        region: str = "us",
    ) -> ProviderResponse:
        """Fetch a single sport-wide odds snapshot across documented NFL scope keys."""
        allowed = set(DOCUMENTED_REQUEST_MARKET_KEYS)
        if not market_keys or not set(market_keys) <= allowed:
            raise ValueError("market keys must be a non-empty subset of documented scope keys")
        response, _ = self._get(
            f"sports/{NFL_SPORT_KEY}/odds",
            regions=region,
            markets=",".join(market_keys),
            oddsFormat="decimal",
            dateFormat="iso",
        )
        return response

    def list_historical_events(self, snapshot_utc: datetime) -> ProviderResponse:
        if snapshot_utc.utcoffset() is None:
            raise ValueError("snapshot_utc must be timezone-aware")
        response, _ = self._get(
            f"historical/sports/{NFL_SPORT_KEY}/events",
            date=snapshot_utc.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            dateFormat="iso",
        )
        payload = response.data
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            return ProviderResponse(
                response.status_code,
                payload["data"],
                response.quota,
                response.raw_payload_ref,
            )
        return response

    def fetch_historical_featured_odds(
        self,
        snapshot_utc: datetime,
        *,
        markets: tuple[str, ...] = FEATURED_MARKET_KEYS,
        region: str = "us",
    ) -> ProviderResponse:
        return self.fetch_historical_odds(snapshot_utc, markets=markets, region=region)

    def fetch_historical_odds(
        self,
        snapshot_utc: datetime,
        *,
        markets: tuple[str, ...] = FEATURED_MARKET_KEYS,
        region: str = "us",
    ) -> ProviderResponse:
        if snapshot_utc.utcoffset() is None:
            raise ValueError("snapshot_utc must be timezone-aware")
        allowed = set(DOCUMENTED_REQUEST_MARKET_KEYS)
        if not markets or not set(markets) <= allowed:
            raise ValueError("market keys must be a non-empty subset of documented scope keys")
        try:
            response, _ = self._get(
                f"historical/sports/{NFL_SPORT_KEY}/odds",
                regions=region,
                markets=",".join(markets),
                oddsFormat="decimal",
                date=snapshot_utc.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                dateFormat="iso",
            )
        except httpx.HTTPStatusError as error:
            upstream = error.response
            quota = {
                name: upstream.headers[name]
                for name in QUOTA_HEADERS
                if name in upstream.headers
            }
            try:
                data = upstream.json()
            except ValueError:
                data = {"message": upstream.text}
            return ProviderResponse(upstream.status_code, data, quota, None)
        return response

    def fetch_historical_event_odds(
        self,
        event_id: str,
        arg2: tuple[str, ...] | datetime,
        arg3: datetime | tuple[str, ...],
        *,
        region: str = "us",
    ) -> ProviderResponse:
        if not event_id:
            raise ValueError("event_id is required")
        if isinstance(arg2, tuple) and isinstance(arg3, datetime):
            market_keys = arg2
            snapshot_utc = arg3
        elif isinstance(arg2, datetime) and isinstance(arg3, tuple):
            snapshot_utc = arg2
            market_keys = arg3
        else:
            raise ValueError("invalid historical event odds arguments")
        if snapshot_utc.utcoffset() is None:
            raise ValueError("snapshot_utc must be timezone-aware")
        allowed = set(DOCUMENTED_REQUEST_MARKET_KEYS)
        if not market_keys or not set(market_keys) <= allowed:
            raise ValueError("market keys must be a non-empty subset of documented scope keys")
        response, _ = self._get(
            f"historical/sports/{NFL_SPORT_KEY}/events/{event_id}/odds",
            regions=region,
            markets=",".join(market_keys),
            oddsFormat="decimal",
            date=snapshot_utc.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            dateFormat="iso",
        )
        payload = response.data
        if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
            return ProviderResponse(
                response.status_code,
                payload["data"],
                response.quota,
                response.raw_payload_ref,
            )
        return response

    def probe_historical_entitlement(self, snapshot_utc: datetime) -> dict[str, Any]:
        if snapshot_utc.utcoffset() is None:
            raise ValueError("snapshot_utc must be timezone-aware")
        response = self._client.get(
            f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events",
            params={
                "apiKey": self._api_key,
                "date": snapshot_utc.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                "dateFormat": "iso",
            },
        )
        quota = {name: response.headers[name] for name in QUOTA_HEADERS if name in response.headers}
        payload: Any = None
        raw_payload_ref: str | None = None
        try:
            payload = response.json()
            if response.status_code == 200:
                reference = self._raw_store.persist("the_odds_api", payload, datetime.now(UTC))
                raw_payload_ref = reference.relative_path
        except Exception:
            payload = None

        if response.status_code == 200:
            data = unwrap_historical_payload(payload)
            event_count = len(data) if isinstance(data, list) else 0
            entitlement = "ENTITLED"
        elif response.status_code in {401, 403, 422}:
            event_count = 0
            entitlement = "NOT_ENTITLED"
        else:
            event_count = 0
            entitlement = "UNKNOWN"
        return {
            "entitlement": entitlement,
            "status_code": response.status_code,
            "event_count": event_count,
            "quota_headers_present": sorted(quota.keys()),
            "raw_payload_ref": raw_payload_ref,
        }
