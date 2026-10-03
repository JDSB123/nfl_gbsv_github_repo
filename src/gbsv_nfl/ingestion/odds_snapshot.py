"""Capture one evidence-backed, directly quoted NFL odds snapshot."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.normalization import normalize_event_odds
from gbsv_nfl.providers.the_odds_api import (
    DOCUMENTED_MARKET_KEYS,
    DOCUMENTED_REQUEST_MARKET_KEYS,
    TheOddsApi,
    validate_regions,
)
from gbsv_nfl.storage.observations import ObservationStore, ObservationWriteResult

KICKOFF_MATCH_TOLERANCE = timedelta(minutes=10)


@dataclass(frozen=True, slots=True)
class OddsSnapshotIngestion:
    game_id: str
    provider_event_id: str
    requested_market_keys: tuple[str, ...]
    observed_count: int
    write_result: ObservationWriteResult
    provider_quote_dates: tuple[date, ...]
    quota_header_names: tuple[str, ...]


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


def capture_next_odds_snapshot(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
    *,
    region: str = "us",
    now_utc: datetime | None = None,
) -> OddsSnapshotIngestion:
    """Persist one next upcoming event with only markets returned by the provider."""
    region = validate_regions(region)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    event, record = _select_next_matching_event(adapter.list_events().data, schedule_records, now)
    provider_event_id = _required_string(event, "id")
    market_discovery = adapter.list_event_markets(provider_event_id, region=region)
    requested_market_keys = _documented_returned_market_keys(market_discovery.data)
    if not requested_market_keys:
        raise ValueError("event market discovery returned no documented 15-cell market keys")
    odds_response = adapter.fetch_event_odds(
        provider_event_id, requested_market_keys, region=region
    )
    if not isinstance(odds_response.data, dict) or odds_response.raw_payload_ref is None:
        raise ValueError("event odds response is missing an immutable raw payload reference")
    observations = normalize_event_odds(
        odds_response.data,
        game_id=record.game.game_id,
        raw_payload_ref=odds_response.raw_payload_ref,
        ingested_at_utc=now,
    )
    if not observations:
        raise ValueError("event odds response contained no supported direct quote observations")
    write_result = observation_store.persist(observations)
    return OddsSnapshotIngestion(
        game_id=record.game.game_id,
        provider_event_id=provider_event_id,
        requested_market_keys=requested_market_keys,
        observed_count=len(observations),
        write_result=write_result,
        provider_quote_dates=tuple(
            sorted({item.provider_timestamp_utc.date() for item in observations})
        ),
        quota_header_names=tuple(sorted({*market_discovery.quota, *odds_response.quota})),
    )


def capture_upcoming_odds_snapshots(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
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
            market_request_attempts.append(
                {"market_keys": list(market_keys), "status": "accepted"}
            )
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
    missing_odds_event_count = 0
    quote_dates: set[date] = set()
    quota_header_names = {name for name in events_response.quota}
    quota_header_names.update(sport_odds_response.quota)
    detail_budget = detail_event_limit
    needs_event_detail_completion = requested_market_keys == DOCUMENTED_MARKET_KEYS["FG"][:3]

    for _, event_payload, record in selected_events:
        provider_event_id = _required_string(event_payload, "id")
        event_observations: list[OddsObservation] = []

        odds_payload = odds_by_event_id.get(provider_event_id)
        if odds_payload is not None:
            event_observations.extend(
                normalize_event_odds(
                    odds_payload,
                    game_id=record.game.game_id,
                    raw_payload_ref=sport_odds_response.raw_payload_ref,
                    ingested_at_utc=now,
                )
            )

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
                    event_observations.extend(
                        normalize_event_odds(
                            detail_response.data,
                            game_id=record.game.game_id,
                            raw_payload_ref=detail_response.raw_payload_ref,
                            ingested_at_utc=now,
                        )
                    )
            detail_budget -= 1

        if not event_observations:
            missing_odds_event_count += 1
            continue
        write_result = observation_store.persist(event_observations)
        total_observed += len(event_observations)
        total_inserted += write_result.inserted_count
        total_duplicates += write_result.duplicate_count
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
    )


def _sport_market_key_negotiation_candidates() -> tuple[tuple[str, ...], ...]:
    """Declared broad-to-narrow requests; every attempt is retained in the result."""
    without_fg_team_totals = tuple(
        key for key in DOCUMENTED_REQUEST_MARKET_KEYS if key != "team_totals"
    )
    fg_core = DOCUMENTED_MARKET_KEYS["FG"][:3]
    return (DOCUMENTED_REQUEST_MARKET_KEYS, without_fg_team_totals, fg_core)


def _select_next_matching_event(
    events_payload: Any,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    now_utc: datetime,
) -> tuple[dict[str, Any], NflverseScheduleRecord]:
    if not isinstance(events_payload, list):
        raise ValueError("NFL events response must be a list")
    candidates: list[tuple[datetime, dict[str, Any], NflverseScheduleRecord]] = []
    for value in events_payload:
        if not isinstance(value, dict):
            continue
        try:
            kickoff = _parse_utc(_required_string(value, "commence_time"))
            record = _match_event_to_schedule(value, schedule_records)
        except ValueError:
            continue
        if kickoff >= now_utc:
            candidates.append((kickoff, value, record))
    if not candidates:
        raise ValueError("no upcoming Odds API event matched the canonical schedule unambiguously")
    _, event, record = min(candidates, key=lambda candidate: candidate[0])
    return event, record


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
        except ValueError:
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
    matches = tuple(
        record
        for record in schedule_records
        if record.game.home_team_id == home_team_id
        and record.game.away_team_id == away_team_id
        and abs(record.game.scheduled_start_utc - kickoff) <= KICKOFF_MATCH_TOLERANCE
    )
    if len(matches) != 1:
        raise ValueError(
            "Odds API event did not match exactly one canonical schedule game by teams and kickoff"
        )
    return matches[0]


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
