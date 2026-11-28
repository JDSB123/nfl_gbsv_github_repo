"""Capture one evidence-backed, directly quoted NFL odds snapshot."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.models import DroppedQuote, OddsObservation
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.normalization import normalize_event_odds
from gbsv_nfl.providers.the_odds_api import (
    ALTERNATE_MARKET_KEYS,
    DOCUMENTED_MARKET_KEYS,
    DOCUMENTED_REQUEST_MARKET_KEYS,
    EXCHANGE_BATCH,
    FEATURED_MARKET_KEYS,
    PLAYER_PROP_MARKET_KEYS,
    TACKLE_PROP_MARKET_KEYS,
    US_MAIN_BATCH,
    TheOddsApi,
    validate_regions,
)
from gbsv_nfl.storage.observation_store import ObservationStoreProtocol
from gbsv_nfl.storage.observations import ObservationWriteResult

logger = logging.getLogger(__name__)

KICKOFF_MATCH_TOLERANCE = timedelta(minutes=10)
KICKOFF_MATCH_TOLERANCE_RELAXED = timedelta(minutes=30)
# Same NFL week: a Thursday-to-Monday slate spans at most 4 days either way.
KICKOFF_MATCH_SAME_WEEK = timedelta(days=4)

# (record, event-odds payload, capture time) -> None; e.g. rec-yds quote recorder.
PropsSink = Callable[["NflverseScheduleRecord", dict[str, Any], datetime], None]


@dataclass(frozen=True, slots=True)
class OddsSnapshotIngestion:
    game_id: str
    provider_event_id: str
    requested_market_keys: tuple[str, ...]
    observed_count: int
    write_result: ObservationWriteResult
    provider_quote_dates: tuple[date, ...]
    quota_header_names: tuple[str, ...]
    dropped_quote_count: int = 0
    dropped_inserted_count: int = 0


@dataclass(frozen=True, slots=True)
class OddsSnapshotEventSkip:
    """An upcoming matched event that yielded no persistable quotes; never silent."""

    game_id: str
    provider_event_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class MarketAvailability:
    """Result of event-level market discovery precheck (1 credit)."""

    provider_event_id: str
    available_markets: tuple[str, ...]
    available_bookmakers: tuple[str, ...]
    quota_header_names: tuple[str, ...]


def precheck_event_markets(
    adapter: TheOddsApi,
    provider_event_id: str,
    *,
    region: str = "us",
) -> MarketAvailability:
    """1-credit market discovery before requesting full odds.

    Returns which documented markets and bookmakers are currently available
    for this event, allowing the caller to request only what exists and
    avoid wasting credits on unavailable markets.
    """
    response = adapter.list_event_markets(provider_event_id, region=region)
    if not isinstance(response.data, dict):
        return MarketAvailability(
            provider_event_id=provider_event_id,
            available_markets=(),
            available_bookmakers=(),
            quota_header_names=tuple(sorted(response.quota)),
        )

    bookmakers_data = response.data.get("bookmakers", [])
    if not isinstance(bookmakers_data, list):
        return MarketAvailability(
            provider_event_id=provider_event_id,
            available_markets=(),
            available_bookmakers=(),
            quota_header_names=tuple(sorted(response.quota)),
        )

    available_markets: set[str] = set()
    available_bookmakers: set[str] = set()

    for bookmaker in bookmakers_data:
        if not isinstance(bookmaker, dict):
            continue
        book_key = bookmaker.get("key")
        if isinstance(book_key, str):
            available_bookmakers.add(book_key)

        markets = bookmaker.get("markets", [])
        if not isinstance(markets, list):
            continue

        for market in markets:
            if not isinstance(market, dict):
                continue
            market_key = market.get("key")
            if isinstance(market_key, str):
                available_markets.add(market_key)

    return MarketAvailability(
        provider_event_id=provider_event_id,
        available_markets=tuple(sorted(available_markets)),
        available_bookmakers=tuple(sorted(available_bookmakers)),
        quota_header_names=tuple(sorted(response.quota)),
    )


@dataclass(frozen=True, slots=True)
class OddsSnapshotMultiIngestion:
    """Result of capturing the next ``requested_event_limit`` upcoming matched events."""

    requested_event_limit: int
    candidate_event_count: int
    captured: tuple[OddsSnapshotIngestion, ...]
    skipped: tuple[OddsSnapshotEventSkip, ...]
    quota_header_names: tuple[str, ...]

    @property
    def observed_count(self) -> int:
        return sum(item.observed_count for item in self.captured)

    @property
    def inserted_count(self) -> int:
        return sum(item.write_result.inserted_count for item in self.captured)

    @property
    def duplicate_count(self) -> int:
        return sum(item.write_result.duplicate_count for item in self.captured)

    @property
    def dropped_quote_count(self) -> int:
        return sum(item.dropped_quote_count for item in self.captured)

    @property
    def game_ids(self) -> tuple[str, ...]:
        return tuple(item.game_id for item in self.captured)

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested_event_limit": self.requested_event_limit,
            "candidate_event_count": self.candidate_event_count,
            "captured_event_count": len(self.captured),
            "skipped_event_count": len(self.skipped),
            "game_ids": list(self.game_ids),
            "observed_count": self.observed_count,
            "inserted_count": self.inserted_count,
            "duplicate_count": self.duplicate_count,
            "dropped_quote_count": self.dropped_quote_count,
            "events": [
                {
                    "game_id": item.game_id,
                    "provider_event_id": item.provider_event_id,
                    "requested_market_keys": list(item.requested_market_keys),
                    "observed_count": item.observed_count,
                    "inserted_count": item.write_result.inserted_count,
                    "duplicate_count": item.write_result.duplicate_count,
                    "dropped_quote_count": item.dropped_quote_count,
                }
                for item in self.captured
            ],
            "skipped": [
                {
                    "game_id": item.game_id,
                    "provider_event_id": item.provider_event_id,
                    "reason": item.reason,
                }
                for item in self.skipped
            ],
            "quota_headers_present": list(self.quota_header_names),
        }


@dataclass(frozen=True, slots=True)
class OddsSnapshotBatchIngestion:
    selected_event_count: int
    matched_event_count: int
    missing_odds_event_count: int
    requested_market_keys: tuple[str, ...]
    observed_count: int
    inserted_count: int
    duplicate_count: int
    provider_quote_dates: tuple[date, ...]
    quota_header_names: tuple[str, ...]
    market_request_attempts: tuple[dict[str, Any], ...] = ()
    dropped_quote_count: int = 0


def capture_next_odds_snapshot(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStoreProtocol,
    *,
    region: str = "us",
    now_utc: datetime | None = None,
) -> OddsSnapshotIngestion:
    """Persist one next upcoming event with only markets returned by the provider."""
    result = capture_next_odds_snapshots(
        adapter,
        schedule_records,
        observation_store,
        region=region,
        max_events=1,
        now_utc=now_utc,
    )
    if not result.captured:
        skip = result.skipped[0]
        raise ValueError(skip.reason)
    return result.captured[0]


def capture_next_odds_snapshots(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStoreProtocol,
    *,
    region: str = "us",
    max_events: int,
    now_utc: datetime | None = None,
) -> OddsSnapshotMultiIngestion:
    """Persist the next ``max_events`` upcoming matched events with full per-event detail.

    Each event is captured through the event-level markets and odds endpoints so every
    documented 15-cell key the provider actually returns is requested. An event that
    yields nothing is recorded in ``skipped`` with its reason; other events still proceed.
    ``max_events`` is the exact event budget, not a boolean.
    """
    if max_events < 1:
        raise ValueError("max_events must be at least 1")
    region = validate_regions(region)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    events_response = adapter.list_events()
    candidates = _select_upcoming_matching_events(events_response.data, schedule_records, now)
    if not candidates:
        raise ValueError("no upcoming Odds API event matched the canonical schedule unambiguously")
    selected = candidates[:max_events]
    quota_header_names: set[str] = set(events_response.quota)
    captured: list[OddsSnapshotIngestion] = []
    skipped: list[OddsSnapshotEventSkip] = []
    for _, event, record in selected:
        provider_event_id = _required_string(event, "id")
        try:
            item = _capture_event_legacy(
                adapter,
                provider_event_id,
                record,
                observation_store,
                region=region,
                now=now,
            )
        except ValueError as error:
            skipped.append(
                OddsSnapshotEventSkip(
                    game_id=record.game.game_id,
                    provider_event_id=provider_event_id,
                    reason=str(error),
                )
            )
            continue
        quota_header_names.update(item.quota_header_names)
        captured.append(item)
    return OddsSnapshotMultiIngestion(
        requested_event_limit=max_events,
        candidate_event_count=len(candidates),
        captured=tuple(captured),
        skipped=tuple(skipped),
        quota_header_names=tuple(sorted(quota_header_names)),
    )


def capture_next_odds_snapshots_enhanced(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStoreProtocol,
    *,
    region: str = "us",
    max_events: int,
    now_utc: datetime | None = None,
    enable_alternates: bool = True,
    enable_sharp_batch: bool = True,
    enable_exchange_batch: bool = True,
    enable_player_props: bool = False,
    props_sink: PropsSink | None = None,
    tackle_extra_bookmakers: tuple[str, ...] = (),
) -> OddsSnapshotMultiIngestion:
    """Enhanced capture with market precheck and batched bookmaker requests.

    Uses 1-credit precheck per event to discover available markets, then
    requests only what exists using efficient named-bookmaker batching.
    """
    if max_events < 1:
        raise ValueError("max_events must be at least 1")
    region = validate_regions(region)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    events_response = adapter.list_events()
    candidates = _select_upcoming_matching_events(events_response.data, schedule_records, now)
    if not candidates:
        raise ValueError("no upcoming Odds API event matched the canonical schedule unambiguously")
    selected = candidates[:max_events]
    quota_header_names: set[str] = set(events_response.quota)
    captured: list[OddsSnapshotIngestion] = []
    skipped: list[OddsSnapshotEventSkip] = []
    for _, event, record in selected:
        provider_event_id = _required_string(event, "id")
        try:
            item = capture_event_with_precheck_and_batching(
                adapter,
                provider_event_id,
                record,
                observation_store,
                region=region,
                now=now,
                enable_alternates=enable_alternates,
                enable_sharp_batch=enable_sharp_batch,
                enable_exchange_batch=enable_exchange_batch,
                enable_player_props=enable_player_props,
                props_sink=props_sink,
                tackle_extra_bookmakers=tackle_extra_bookmakers,
            )
        except ValueError as error:
            skipped.append(
                OddsSnapshotEventSkip(
                    game_id=record.game.game_id,
                    provider_event_id=provider_event_id,
                    reason=str(error),
                )
            )
            continue
        quota_header_names.update(item.quota_header_names)
        captured.append(item)
    return OddsSnapshotMultiIngestion(
        requested_event_limit=max_events,
        candidate_event_count=len(candidates),
        captured=tuple(captured),
        skipped=tuple(skipped),
        quota_header_names=tuple(sorted(quota_header_names)),
    )


def _capture_event(
    adapter: TheOddsApi,
    provider_event_id: str,
    record: NflverseScheduleRecord,
    observation_store: ObservationStoreProtocol,
    *,
    region: str,
    now: datetime,
) -> OddsSnapshotIngestion:
    market_discovery = adapter.list_event_markets(provider_event_id, region=region)
    requested_market_keys = _documented_returned_market_keys(market_discovery.data)
    if not requested_market_keys:
        raise ValueError("event market discovery returned no documented 15-cell market keys")
    odds_response = adapter.fetch_event_odds(
        provider_event_id, requested_market_keys, region=region
    )
    if not isinstance(odds_response.data, dict) or odds_response.raw_payload_ref is None:
        raise ValueError("event odds response is missing an immutable raw payload reference")
    normalized = normalize_event_odds(
        odds_response.data,
        game_id=record.game.game_id,
        raw_payload_ref=odds_response.raw_payload_ref,
        ingested_at_utc=now,
    )
    if not normalized.observations:
        raise ValueError("event odds response contained no supported direct quote observations")
    silver = observation_store.persist_normalized(normalized.observations, normalized.dropped)
    return OddsSnapshotIngestion(
        game_id=record.game.game_id,
        provider_event_id=provider_event_id,
        requested_market_keys=requested_market_keys,
        observed_count=len(normalized.observations),
        write_result=silver.observations,
        provider_quote_dates=tuple(
            sorted({item.provider_timestamp_utc.date() for item in normalized.observations})
        ),
        quota_header_names=tuple(sorted({*market_discovery.quota, *odds_response.quota})),
        dropped_quote_count=len(normalized.dropped),
        dropped_inserted_count=silver.dropped_inserted_count,
    )


def merge_tackle_extra_books(
    adapter: TheOddsApi,
    provider_event_id: str,
    payload: dict[str, Any] | None,
    bookmakers: tuple[str, ...],
    quota_names: set[str],
) -> dict[str, Any] | None:
    """Add tackle-prop quotes from named extra books (e.g. us2) to the props payload.

    One named-bookmaker request for the two tackle markets only (~2 credits). Books already
    in ``payload`` are kept as-is; the input payload is never mutated. Failures leave the
    payload unchanged (the props side-channel must never break odds capture).
    """
    try:
        response = adapter.fetch_event_odds_with_bookmakers(
            provider_event_id, TACKLE_PROP_MARKET_KEYS, bookmakers[:10]
        )
    except (httpx.HTTPError, ValueError):
        logger.warning("tackle extra-book fetch failed for event %s", provider_event_id)
        return payload
    quota_names.update(response.quota)
    extra = response.data if isinstance(response.data, dict) else {}
    extra_books = [b for b in extra.get("bookmakers") or [] if isinstance(b, dict)]
    if not extra_books:
        return payload
    base = (
        dict(payload)
        if payload is not None
        else {
            k: extra[k]
            for k in ("id", "sport_key", "commence_time", "home_team", "away_team")
            if k in extra
        }
    )
    present = {b.get("key") for b in base.get("bookmakers") or [] if isinstance(b, dict)}
    base["bookmakers"] = [
        *(base.get("bookmakers") or []),
        *(b for b in extra_books if b.get("key") not in present),
    ]
    return base


def capture_event_with_precheck_and_batching(
    adapter: TheOddsApi,
    provider_event_id: str,
    record: NflverseScheduleRecord,
    observation_store: ObservationStoreProtocol,
    *,
    region: str,
    now: datetime,
    enable_alternates: bool = True,
    enable_sharp_batch: bool = True,
    enable_exchange_batch: bool = True,
    enable_player_props: bool = False,
    props_sink: PropsSink | None = None,
    tackle_extra_bookmakers: tuple[str, ...] = (),
) -> OddsSnapshotIngestion:
    """Enhanced event capture with market precheck and batched bookmaker requests.

    Flow:
    1. Market precheck (1 credit) to discover available markets/books
    2. Request only available main+period markets from region
    3. If alternates enabled and available, request with US main batch (~10 books)
    4. If sharp batch enabled, request Pinnacle via eu region or named bookmakers
    5. If exchange batch enabled, request exchanges via us_ex or named bookmakers
    6. If player props enabled and available, request props (storage only)

    Named bookmaker batching: up to 10 bookmakers = 1 credit per market.
    This minimizes credits compared to full-region requests when targeting
    specific sharp/exchange books.
    """
    # 1. Precheck markets (1 credit)
    availability = precheck_event_markets(adapter, provider_event_id, region=region)
    if not availability.available_markets:
        raise ValueError("event market precheck returned no markets")

    all_observations: list[OddsObservation] = []
    all_dropped: list[DroppedQuote] = []
    all_quota_names: set[str] = set(availability.quota_header_names)

    # 2. Main + period markets (spreads, totals, ML, team totals for 1Q/1H/FG)
    main_period_keys = tuple(
        key for key in DOCUMENTED_REQUEST_MARKET_KEYS if key in availability.available_markets
    )
    if main_period_keys:
        main_response = adapter.fetch_event_odds(provider_event_id, main_period_keys, region=region)
        all_quota_names.update(main_response.quota)
        if isinstance(main_response.data, dict) and main_response.raw_payload_ref:
            normalized = normalize_event_odds(
                main_response.data,
                game_id=record.game.game_id,
                raw_payload_ref=main_response.raw_payload_ref,
                ingested_at_utc=now,
            )
            all_observations.extend(normalized.observations)
            all_dropped.extend(normalized.dropped)

    # 3. Alternates with US main batch (DK, FD, MGM, Hard Rock)
    if enable_alternates:
        alternate_keys = tuple(
            key for key in ALTERNATE_MARKET_KEYS if key in availability.available_markets
        )
        us_books = tuple(
            book for book in US_MAIN_BATCH if book in availability.available_bookmakers
        )
        if alternate_keys and us_books:
            try:
                alt_response = adapter.fetch_event_odds_with_bookmakers(
                    provider_event_id,
                    alternate_keys,
                    us_books,
                    region=region,
                )
                all_quota_names.update(alt_response.quota)
                if isinstance(alt_response.data, dict) and alt_response.raw_payload_ref:
                    normalized = normalize_event_odds(
                        alt_response.data,
                        game_id=record.game.game_id,
                        raw_payload_ref=alt_response.raw_payload_ref,
                        ingested_at_utc=now,
                    )
                    all_observations.extend(normalized.observations)
                    all_dropped.extend(normalized.dropped)
            except httpx.HTTPStatusError:
                pass  # Alternates may not be available for all events

    # 4. Sharp batch (Pinnacle via eu region)
    if enable_sharp_batch and "pinnacle" in availability.available_bookmakers:
        sharp_regions = validate_regions("eu")
        try:
            sharp_response = adapter.fetch_event_odds(
                provider_event_id, main_period_keys, region=sharp_regions
            )
            all_quota_names.update(sharp_response.quota)
            if isinstance(sharp_response.data, dict) and sharp_response.raw_payload_ref:
                normalized = normalize_event_odds(
                    sharp_response.data,
                    game_id=record.game.game_id,
                    raw_payload_ref=sharp_response.raw_payload_ref,
                    ingested_at_utc=now,
                )
                all_observations.extend(normalized.observations)
                all_dropped.extend(normalized.dropped)
        except httpx.HTTPStatusError:
            pass

    # 5. Exchange batch via us_ex region or named bookmakers
    if enable_exchange_batch:
        exchange_books = tuple(
            book for book in EXCHANGE_BATCH if book in availability.available_bookmakers
        )
        if exchange_books:
            try:
                # Use us_ex region if available, else named bookmakers
                ex_regions = validate_regions("us_ex")
                exchange_response = adapter.fetch_event_odds(
                    provider_event_id, main_period_keys, region=ex_regions
                )
                all_quota_names.update(exchange_response.quota)
                if isinstance(exchange_response.data, dict) and exchange_response.raw_payload_ref:
                    normalized = normalize_event_odds(
                        exchange_response.data,
                        game_id=record.game.game_id,
                        raw_payload_ref=exchange_response.raw_payload_ref,
                        ingested_at_utc=now,
                    )
                    all_observations.extend(normalized.observations)
                    all_dropped.extend(normalized.dropped)
            except (httpx.HTTPStatusError, ValueError):
                pass  # us_ex may not be in configured regions

    # 6. Player props (storage only, behind flag)
    if enable_player_props:
        prop_keys = tuple(
            key for key in PLAYER_PROP_MARKET_KEYS if key in availability.available_markets
        )
        props_payload: dict[str, Any] | None = None
        if prop_keys:
            try:
                # Player props are US-book markets; request "us" only to bound quota.
                props_response = adapter.fetch_event_odds(provider_event_id, prop_keys, region="us")
                all_quota_names.update(props_response.quota)
                if isinstance(props_response.data, dict):
                    props_payload = props_response.data
                # Raw payload is persisted by the adapter (raw/provider=the_odds_api) and
                # synced to blob after capture; props are history for research, not inputs.
            except (httpx.HTTPStatusError, ValueError):
                logger.warning(
                    "player props fetch failed for event %s", provider_event_id, exc_info=True
                )
        if tackle_extra_bookmakers:
            props_payload = merge_tackle_extra_books(
                adapter, provider_event_id, props_payload, tackle_extra_bookmakers, all_quota_names
            )
        if props_sink is not None and props_payload is not None:
            try:
                props_sink(record, props_payload, now)
            except Exception:  # props side-channel must never break odds capture
                logging.getLogger(__name__).warning("props sink failed", exc_info=True)

    if not all_observations:
        raise ValueError("no observations captured from any batch")

    silver = observation_store.persist_normalized(all_observations, all_dropped)
    return OddsSnapshotIngestion(
        game_id=record.game.game_id,
        provider_event_id=provider_event_id,
        requested_market_keys=main_period_keys,
        observed_count=len(all_observations),
        write_result=silver.observations,
        provider_quote_dates=tuple(
            sorted({item.provider_timestamp_utc.date() for item in all_observations})
        ),
        quota_header_names=tuple(sorted(all_quota_names)),
        dropped_quote_count=len(all_dropped),
        dropped_inserted_count=silver.dropped_inserted_count,
    )


def _capture_event_legacy(
    adapter: TheOddsApi,
    provider_event_id: str,
    record: NflverseScheduleRecord,
    observation_store: ObservationStoreProtocol,
    *,
    region: str,
    now: datetime,
) -> OddsSnapshotIngestion:
    market_discovery = adapter.list_event_markets(provider_event_id, region=region)
    requested_market_keys = _documented_returned_market_keys(market_discovery.data)
    if not requested_market_keys:
        raise ValueError("event market discovery returned no documented 15-cell market keys")
    odds_response = adapter.fetch_event_odds(
        provider_event_id, requested_market_keys, region=region
    )
    if not isinstance(odds_response.data, dict) or odds_response.raw_payload_ref is None:
        raise ValueError("event odds response is missing an immutable raw payload reference")
    normalized = normalize_event_odds(
        odds_response.data,
        game_id=record.game.game_id,
        raw_payload_ref=odds_response.raw_payload_ref,
        ingested_at_utc=now,
    )
    if not normalized.observations:
        raise ValueError("event odds response contained no supported direct quote observations")
    silver = observation_store.persist_normalized(normalized.observations, normalized.dropped)
    return OddsSnapshotIngestion(
        game_id=record.game.game_id,
        provider_event_id=provider_event_id,
        requested_market_keys=requested_market_keys,
        observed_count=len(normalized.observations),
        write_result=silver.observations,
        provider_quote_dates=tuple(
            sorted({item.provider_timestamp_utc.date() for item in normalized.observations})
        ),
        quota_header_names=tuple(sorted({*market_discovery.quota, *odds_response.quota})),
        dropped_quote_count=len(normalized.dropped),
        dropped_inserted_count=silver.dropped_inserted_count,
    )


def capture_upcoming_odds_snapshots(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStoreProtocol,
    *,
    region: str = "us",
    max_events: int | None = None,
    detail_event_limit: int = 5,
    now_utc: datetime | None = None,
) -> OddsSnapshotBatchIngestion:
    """Persist directly quoted odds for upcoming matched events from one sport-wide snapshot."""
    region = validate_regions(region)
    if max_events is not None and max_events < 1:
        raise ValueError("max_events must be at least 1 when provided")
    if detail_event_limit < 0:
        raise ValueError("detail_event_limit must be non-negative")

    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    events_response = adapter.list_events()
    selected_events = _select_upcoming_matching_events(events_response.data, schedule_records, now)
    if max_events is not None:
        selected_events = selected_events[:max_events]
    if not selected_events:
        raise ValueError("no upcoming Odds API event matched the canonical schedule unambiguously")

    requested_market_keys: tuple[str, ...] | None = None
    sport_odds_response = None
    last_market_error: Exception | None = None
    market_request_attempts: list[dict[str, Any]] = []
    for market_keys in _sport_market_key_negotiation_candidates():
        try:
            sport_odds_response = adapter.fetch_sport_odds(market_keys, region=region)
            requested_market_keys = market_keys
            market_request_attempts.append({"market_keys": list(market_keys), "status": "accepted"})
            break
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 422:
                raise
            market_request_attempts.append(
                {
                    "market_keys": list(market_keys),
                    "status": "rejected",
                    "status_code": 422,
                }
            )
            last_market_error = error

    if sport_odds_response is None or requested_market_keys is None:
        raise ValueError(
            "no supported market-key set accepted by sport odds endpoint"
        ) from last_market_error

    if (
        not isinstance(sport_odds_response.data, list)
        or sport_odds_response.raw_payload_ref is None
    ):
        raise ValueError("sport odds response is missing list payload or immutable raw reference")

    odds_by_event_id = {
        _required_string(event_payload, "id"): event_payload
        for event_payload in sport_odds_response.data
        if isinstance(event_payload, dict)
    }

    total_observed = 0
    total_inserted = 0
    total_duplicates = 0
    total_dropped = 0
    missing_odds_event_count = 0
    quote_dates: set[date] = set()
    quota_header_names = {name for name in events_response.quota}
    quota_header_names.update(sport_odds_response.quota)
    detail_budget = detail_event_limit
    needs_event_detail_completion = requested_market_keys == DOCUMENTED_MARKET_KEYS["FG"][:3]

    for _, event_payload, record in selected_events:
        provider_event_id = _required_string(event_payload, "id")
        event_observations: list[OddsObservation] = []
        event_dropped: list[DroppedQuote] = []

        odds_payload = odds_by_event_id.get(provider_event_id)
        if odds_payload is not None:
            normalized = normalize_event_odds(
                odds_payload,
                game_id=record.game.game_id,
                raw_payload_ref=sport_odds_response.raw_payload_ref,
                ingested_at_utc=now,
            )
            event_observations.extend(normalized.observations)
            event_dropped.extend(normalized.dropped)

        if needs_event_detail_completion and detail_budget > 0:
            market_discovery = adapter.list_event_markets(provider_event_id, region=region)
            detail_keys = _documented_returned_market_keys(market_discovery.data)
            quota_header_names.update(market_discovery.quota)
            if detail_keys:
                detail_response = adapter.fetch_event_odds(
                    provider_event_id, detail_keys, region=region
                )
                quota_header_names.update(detail_response.quota)
                if (
                    isinstance(detail_response.data, dict)
                    and detail_response.raw_payload_ref is not None
                ):
                    detail_normalized = normalize_event_odds(
                        detail_response.data,
                        game_id=record.game.game_id,
                        raw_payload_ref=detail_response.raw_payload_ref,
                        ingested_at_utc=now,
                    )
                    event_observations.extend(detail_normalized.observations)
                    event_dropped.extend(detail_normalized.dropped)
            detail_budget -= 1

        if not event_observations:
            missing_odds_event_count += 1
            continue
        silver = observation_store.persist_normalized(event_observations, event_dropped)
        total_observed += len(event_observations)
        total_inserted += silver.observations.inserted_count
        total_duplicates += silver.observations.duplicate_count
        total_dropped += len(event_dropped)
        quote_dates.update(item.provider_timestamp_utc.date() for item in event_observations)

    return OddsSnapshotBatchIngestion(
        selected_event_count=len(selected_events),
        matched_event_count=len(selected_events) - missing_odds_event_count,
        missing_odds_event_count=missing_odds_event_count,
        requested_market_keys=requested_market_keys,
        observed_count=total_observed,
        inserted_count=total_inserted,
        duplicate_count=total_duplicates,
        provider_quote_dates=tuple(sorted(quote_dates)),
        quota_header_names=tuple(sorted(quota_header_names)),
        market_request_attempts=tuple(market_request_attempts),
        dropped_quote_count=total_dropped,
    )


def _sport_market_key_negotiation_candidates() -> tuple[tuple[str, ...], ...]:
    """Declared broad-to-narrow requests; every attempt is retained in the result."""
    without_fg_team_totals = tuple(
        key for key in DOCUMENTED_REQUEST_MARKET_KEYS if key != "team_totals"
    )
    fg_core = DOCUMENTED_MARKET_KEYS["FG"][:3]
    return (DOCUMENTED_REQUEST_MARKET_KEYS, without_fg_team_totals, fg_core)


def _select_upcoming_matching_events(
    events_payload: Any,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    now_utc: datetime,
) -> list[tuple[datetime, dict[str, Any], NflverseScheduleRecord]]:
    if not isinstance(events_payload, list):
        raise ValueError("NFL events response must be a list")
    candidates: list[tuple[datetime, dict[str, Any], NflverseScheduleRecord]] = []
    for value in events_payload:
        if not isinstance(value, dict):
            continue
        try:
            kickoff = _parse_utc(_required_string(value, "commence_time"))
            record = _match_event_to_schedule(value, schedule_records)
        except ValueError as error:
            # Log unmatched events instead of silently skipping
            try:
                event_id = value.get("id", "unknown")
                home_team = value.get("home_team", "unknown")
                away_team = value.get("away_team", "unknown")
                commence_time = value.get("commence_time", "unknown")
                logger.warning(
                    "Unmatched event skipped: event_id=%s, home=%s, away=%s, "
                    "commence_time=%s, reason=%s",
                    event_id,
                    home_team,
                    away_team,
                    commence_time,
                    str(error),
                )
            except Exception:
                logger.warning("Unmatched event skipped (error extracting details): %s", str(error))
            continue
        if kickoff >= now_utc:
            candidates.append((kickoff, value, record))
    candidates.sort(key=lambda candidate: candidate[0])
    return candidates


def _match_event_to_schedule(
    event: dict[str, Any], schedule_records: tuple[NflverseScheduleRecord, ...]
) -> NflverseScheduleRecord:
    home_team_id = resolve_team(_required_string(event, "home_team")).team_id
    away_team_id = resolve_team(_required_string(event, "away_team")).team_id
    kickoff = _parse_utc(_required_string(event, "commence_time"))

    # First try strict tolerance
    strict_matches = tuple(
        record
        for record in schedule_records
        if record.game.home_team_id == home_team_id
        and record.game.away_team_id == away_team_id
        and abs(record.game.scheduled_start_utc - kickoff) <= KICKOFF_MATCH_TOLERANCE
    )
    if len(strict_matches) == 1:
        return strict_matches[0]

    # If no strict match, try relaxed tolerance for same teams
    team_matches = tuple(
        record
        for record in schedule_records
        if record.game.home_team_id == home_team_id
        and record.game.away_team_id == away_team_id
        and abs(record.game.scheduled_start_utc - kickoff) <= KICKOFF_MATCH_TOLERANCE_RELAXED
    )

    if len(team_matches) == 1:
        offset = abs(team_matches[0].game.scheduled_start_utc - kickoff)
        logger.info(
            "Matched event with relaxed kickoff tolerance: game_id=%s, offset=%s",
            team_matches[0].game.game_id,
            offset,
        )
        return team_matches[0]

    if len(team_matches) > 1:
        # Pick the closest match
        closest = min(team_matches, key=lambda r: abs(r.game.scheduled_start_utc - kickoff))
        offset = abs(closest.game.scheduled_start_utc - kickoff)
        logger.info(
            "Matched event to closest candidate with relaxed tolerance: game_id=%s, offset=%s",
            closest.game.game_id,
            offset,
        )
        return closest

    # Kickoff moved (e.g. a league time change nflverse has not picked up yet): accept the
    # event only when exactly one game with the same home and away teams is in the same
    # NFL week window. Two or more candidates stay unmatched.
    week_matches = tuple(
        record
        for record in schedule_records
        if record.game.home_team_id == home_team_id
        and record.game.away_team_id == away_team_id
        and abs(record.game.scheduled_start_utc - kickoff) <= KICKOFF_MATCH_SAME_WEEK
    )
    if len(week_matches) == 1:
        logger.warning(
            "KICKOFF_MISMATCH: matched Odds API event to the only same-week game: "
            "game_id=%s, %s@%s, schedule_kickoff=%s, provider_kickoff=%s, offset=%s",
            week_matches[0].game.game_id,
            away_team_id,
            home_team_id,
            week_matches[0].game.scheduled_start_utc.isoformat(),
            kickoff.isoformat(),
            abs(week_matches[0].game.scheduled_start_utc - kickoff),
        )
        return week_matches[0]

    raise ValueError(
        "Odds API event did not match exactly one canonical schedule game by teams and kickoff"
    )


def _documented_returned_market_keys(payload: Any) -> tuple[str, ...]:
    if not isinstance(payload, dict):
        raise ValueError("event market discovery response must be an object")
    bookmakers = payload.get("bookmakers")
    if not isinstance(bookmakers, list):
        raise ValueError("event market discovery response lacks bookmakers")
    returned_keys = {
        market.get("key")
        for bookmaker in bookmakers
        if isinstance(bookmaker, dict)
        for market in bookmaker.get("markets", [])
        if isinstance(market, dict) and isinstance(market.get("key"), str)
    }
    return tuple(
        key
        for segment in ("1Q", "1H", "FG")
        for key in DOCUMENTED_MARKET_KEYS[segment]
        if key in returned_keys
    )


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"invalid provider event timestamp: {value!r}") from error
    if parsed.utcoffset() is None:
        raise ValueError("provider event timestamp must be timezone-aware")
    return parsed.astimezone(UTC)


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"provider event lacks non-empty {key}")
    return value


@dataclass(frozen=True, slots=True)
class FeaturedSlateIngestion:
    """One sport-wide FG featured snapshot covering events beyond the detail budget."""

    event_count: int
    matched_game_ids: tuple[str, ...]
    observed_count: int
    inserted_count: int
    skipped_game_ids: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_count": self.event_count,
            "matched_game_count": len(self.matched_game_ids),
            "observed_count": self.observed_count,
            "inserted_count": self.inserted_count,
            "skipped_game_count": len(self.skipped_game_ids),
        }


def capture_featured_slate_odds(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStoreProtocol,
    *,
    region: str = "us",
    now_utc: datetime | None = None,
    exclude_game_ids: frozenset[str] = frozenset(),
) -> FeaturedSlateIngestion:
    """Persist FG spread/total/moneyline for every listed upcoming event in one call.

    The hourly detail capture spends its event budget on the nearest kickoffs, so games a
    week or more out were never re-quoted and the board kept showing their oldest
    (preseason) prints. One sport-wide ``/odds`` request (cost: 3 markets x regions)
    refreshes the FG quotes of every listed game; games already captured in detail this
    run are skipped so their richer snapshot is not duplicated.
    """
    region = validate_regions(region)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    response = adapter.fetch_sport_odds(FEATURED_MARKET_KEYS, region=region)
    events = response.data
    if not isinstance(events, list):
        raise ValueError("sport odds payload must be a list of events")
    if response.raw_payload_ref is None:
        raise ValueError("sport odds response is missing an immutable raw payload reference")
    candidates = _select_upcoming_matching_events(events, schedule_records, now)
    observations: list[OddsObservation] = []
    dropped: list[DroppedQuote] = []
    matched: list[str] = []
    skipped: list[str] = []
    for _, event, record in candidates:
        game_id = record.game.game_id
        if game_id in exclude_game_ids:
            skipped.append(game_id)
            continue
        normalized = normalize_event_odds(
            event,
            game_id=game_id,
            raw_payload_ref=response.raw_payload_ref,
            ingested_at_utc=now,
        )
        observations.extend(normalized.observations)
        dropped.extend(normalized.dropped)
        matched.append(game_id)
    silver = observation_store.persist_normalized(observations, dropped)
    return FeaturedSlateIngestion(
        event_count=len(events),
        matched_game_ids=tuple(matched),
        observed_count=len(observations),
        inserted_count=silver.observations.inserted_count,
        skipped_game_ids=tuple(skipped),
    )
