"""Capture one evidence-backed, directly quoted NFL odds snapshot."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.normalization import normalize_event_odds
from gbsv_nfl.providers.the_odds_api import DOCUMENTED_MARKET_KEYS, TheOddsApi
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


def capture_next_odds_snapshot(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
    *,
    now_utc: datetime | None = None,
) -> OddsSnapshotIngestion:
    """Persist one next upcoming event with only markets returned by the provider."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    event, record = _select_next_matching_event(adapter.list_events().data, schedule_records, now)
    provider_event_id = _required_string(event, "id")
    market_discovery = adapter.list_event_markets(provider_event_id)
    requested_market_keys = _documented_returned_market_keys(market_discovery.data)
    if not requested_market_keys:
        raise ValueError("event market discovery returned no documented 15-cell market keys")
    odds_response = adapter.fetch_event_odds(provider_event_id, requested_market_keys)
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
