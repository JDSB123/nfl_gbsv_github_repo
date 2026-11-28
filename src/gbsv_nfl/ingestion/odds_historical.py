"""Persist historical Odds API featured snapshots without fabricating quotes."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from gbsv_nfl.canonical.clock import ensure_utc
from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.models import DroppedQuote, OddsObservation
from gbsv_nfl.ingestion.odds_snapshot import KICKOFF_MATCH_TOLERANCE
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.normalization import normalize_event_odds
from gbsv_nfl.providers.the_odds_api import (
    ADDITIONAL_MARKET_KEYS,
    FEATURED_MARKET_KEYS,
    TheOddsApi,
    unwrap_historical_payload,
)
from gbsv_nfl.storage.observations import ObservationStore, ObservationWriteResult


@dataclass(frozen=True, slots=True)
class HistoricalOddsIngestion:
    as_of_utc: datetime
    snapshot_timestamp: str | None
    requested_markets: tuple[str, ...]
    event_count: int
    matched_count: int
    unmatched_count: int
    observed_count: int
    write_result: ObservationWriteResult
    unmatched_event_ids: tuple[str, ...]
    quota_header_names: tuple[str, ...]
    regions: str
    dropped_quote_count: int = 0


def ingest_historical_featured_snapshot(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
    as_of_utc: datetime,
    *,
    markets: tuple[str, ...] = FEATURED_MARKET_KEYS,
    ingested_at_utc: datetime | None = None,
    region: str,
) -> HistoricalOddsIngestion:
    now = (ingested_at_utc or datetime.now(UTC)).astimezone(UTC)
    response = adapter.fetch_historical_featured_odds(
        as_of_utc, markets=markets, region=region
    )
    envelope = response.data if isinstance(response.data, dict) else {}
    snapshot_timestamp = envelope.get("timestamp") if isinstance(envelope, dict) else None
    events = unwrap_historical_payload(response.data)
    if not isinstance(events, list):
        raise ValueError("historical odds payload data must be a list of events")
    observations: list[OddsObservation] = []
    dropped: list[DroppedQuote] = []
    unmatched: list[str] = []
    matched = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        record = _try_match_event(event, schedule_records)
        event_id = str(event.get("id") or "")
        if record is None:
            if event_id:
                unmatched.append(event_id)
            continue
        matched += 1
        if response.raw_payload_ref is None:
            raise ValueError(
                "historical odds response is missing an immutable raw payload reference"
            )
        normalized = normalize_event_odds(
            event,
            game_id=record.game.game_id,
            raw_payload_ref=response.raw_payload_ref,
            ingested_at_utc=now,
            source="odds_api_historical",
            available_at_utc=as_of_utc,
        )
        observations.extend(normalized.observations)
        dropped.extend(normalized.dropped)
    silver = observation_store.persist_normalized(observations, dropped)
    return HistoricalOddsIngestion(
        as_of_utc=ensure_utc(as_of_utc, "as_of_utc"),
        snapshot_timestamp=str(snapshot_timestamp) if snapshot_timestamp else None,
        requested_markets=markets,
        event_count=len(events),
        matched_count=matched,
        unmatched_count=len(unmatched),
        observed_count=len(observations),
        write_result=silver.observations,
        unmatched_event_ids=tuple(unmatched),
        quota_header_names=tuple(sorted(response.quota)),
        regions=region,
        dropped_quote_count=len(dropped),
    )


def _try_match_event(
    event: dict[str, Any], schedule_records: tuple[NflverseScheduleRecord, ...]
) -> NflverseScheduleRecord | None:
    try:
        home_team_id = resolve_team(str(event["home_team"])).team_id
        away_team_id = resolve_team(str(event["away_team"])).team_id
        kickoff = datetime.fromisoformat(str(event["commence_time"]).replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return None
    if kickoff.utcoffset() is None:
        return None
    kickoff = kickoff.astimezone(UTC)
    matches = tuple(
        record
        for record in schedule_records
        if record.game.home_team_id == home_team_id
        and record.game.away_team_id == away_team_id
        and abs(record.game.scheduled_start_utc - kickoff) <= KICKOFF_MATCH_TOLERANCE
    )
    if len(matches) != 1:
        return None
    return matches[0]


def default_historical_as_of_times() -> tuple[datetime, ...]:
    """Sparse 2025 regular-season Sunday snapshots. Expand only with quota evidence."""
    return (
        datetime(2025, 9, 7, 17, 0, tzinfo=UTC),
        datetime(2025, 10, 5, 17, 0, tzinfo=UTC),
        datetime(2025, 11, 9, 17, 0, tzinfo=UTC),
        datetime(2025, 12, 7, 17, 0, tzinfo=UTC),
        datetime(2026, 1, 4, 18, 0, tzinfo=UTC),
    )


def weekly_historical_as_of_times(season: int = 2025) -> tuple[datetime, ...]:
    """Sunday 17:00 UTC stamps for every regular-season week. Quota evidence exists."""
    starts = {
        2024: datetime(2024, 9, 8, 17, 0, tzinfo=UTC),
        2025: datetime(2025, 9, 7, 17, 0, tzinfo=UTC),
    }
    start = starts.get(season)
    if start is None:
        raise ValueError(f"no weekly stamp calendar for season {season}")
    return tuple(start + timedelta(days=7 * week) for week in range(18))


def weekend_open_as_of_times(season: int = 2025) -> tuple[datetime, ...]:
    """Friday and Saturday 17:00 UTC stamps. Needed for Pinnacle 1H two-print CLV."""
    stamps: list[datetime] = []
    for sunday in weekly_historical_as_of_times(season):
        stamps.append(sunday - timedelta(days=2))
        stamps.append(sunday - timedelta(days=1))
    return tuple(stamps)


def default_historical_open_as_of_times() -> tuple[datetime, ...]:
    """Thursday prints three days before each Sunday snapshot, for two-print CLV."""
    return tuple(stamp - timedelta(days=3) for stamp in default_historical_as_of_times())


def remaining_quota(quota: dict[str, str]) -> int | None:
    raw = quota.get("x-requests-remaining")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def quote_dates(as_of_utc: datetime) -> date:
    return ensure_utc(as_of_utc, "as_of_utc").date()


def _payload_market_keys(events: list[Any]) -> set[str]:
    keys: set[str] = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        for book in event.get("bookmakers") or []:
            if not isinstance(book, dict):
                continue
            for market in book.get("markets") or []:
                if isinstance(market, dict) and isinstance(market.get("key"), str):
                    keys.add(str(market["key"]))
    return keys


def ingest_historical_period_snapshot(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
    as_of_utc: datetime,
    *,
    markets: tuple[str, ...] = ADDITIONAL_MARKET_KEYS,
    ingested_at_utc: datetime | None = None,
    region: str = "us",
) -> HistoricalOddsIngestion:
    """Period/team-total historical quotes. Sport-level first; event-level if needed."""
    now = (ingested_at_utc or datetime.now(UTC)).astimezone(UTC)
    sport = adapter.fetch_historical_odds(as_of_utc, markets=markets, region=region)
    events = unwrap_historical_payload(sport.data)
    sport_list = events if isinstance(events, list) else []
    returned = _payload_market_keys(sport_list)
    additional_hit = bool(returned & set(markets))
    if sport.status_code == 200 and additional_hit and sport.raw_payload_ref is not None:
        return _ingest_event_list(
            sport_list,
            snapshot_timestamp=(
                sport.data.get("timestamp") if isinstance(sport.data, dict) else None
            ),
            raw_payload_ref=sport.raw_payload_ref,
            schedule_records=schedule_records,
            observation_store=observation_store,
            as_of_utc=as_of_utc,
            markets=markets,
            now=now,
            quota_names=tuple(sorted(sport.quota)),
            region=region,
        )
    return _ingest_period_event_level(
        adapter,
        schedule_records,
        observation_store,
        as_of_utc,
        markets=markets,
        now=now,
        region=region,
    )


def _ingest_event_list(
    events: list[Any],
    *,
    snapshot_timestamp: object,
    raw_payload_ref: str,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
    as_of_utc: datetime,
    markets: tuple[str, ...],
    now: datetime,
    quota_names: tuple[str, ...],
    region: str,
) -> HistoricalOddsIngestion:
    observations: list[OddsObservation] = []
    dropped: list[DroppedQuote] = []
    unmatched: list[str] = []
    matched = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        record = _try_match_event(event, schedule_records)
        event_id = str(event.get("id") or "")
        if record is None:
            if event_id:
                unmatched.append(event_id)
            continue
        matched += 1
        normalized = normalize_event_odds(
            event,
            game_id=record.game.game_id,
            raw_payload_ref=raw_payload_ref,
            ingested_at_utc=now,
            source="odds_api_historical",
            available_at_utc=as_of_utc,
        )
        observations.extend(normalized.observations)
        dropped.extend(normalized.dropped)
    silver = observation_store.persist_normalized(observations, dropped)
    return HistoricalOddsIngestion(
        as_of_utc=ensure_utc(as_of_utc, "as_of_utc"),
        snapshot_timestamp=str(snapshot_timestamp) if snapshot_timestamp else None,
        requested_markets=markets,
        event_count=len(events),
        matched_count=matched,
        unmatched_count=len(unmatched),
        observed_count=len(observations),
        write_result=silver.observations,
        unmatched_event_ids=tuple(unmatched),
        quota_header_names=quota_names,
        regions=region,
        dropped_quote_count=len(dropped),
    )


def _ingest_period_event_level(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
    as_of_utc: datetime,
    *,
    markets: tuple[str, ...],
    now: datetime,
    region: str,
) -> HistoricalOddsIngestion:
    listed = adapter.list_historical_events(as_of_utc)
    payload = unwrap_historical_payload(listed.data)
    listed_events = [
        event
        for event in payload
        if isinstance(event, dict) and event.get("id")
    ] if isinstance(payload, list) else []
    event_ids = [str(event["id"]) for event in listed_events]
    observations: list[OddsObservation] = []
    dropped: list[DroppedQuote] = []
    unmatched: list[str] = []
    # Don't spend per-event credits on listed events that clearly fall outside the
    # requested schedule records (e.g. other kickoff slots). Events listed without
    # team/kickoff fields are still fetched and matched from the odds payload.
    fetch_ids: list[str] = []
    for listed_event in listed_events:
        event_id = str(listed_event["id"])
        identifiable = all(
            listed_event.get(key) for key in ("home_team", "away_team", "commence_time")
        )
        if identifiable and _try_match_event(listed_event, schedule_records) is None:
            unmatched.append(event_id)
            continue
        fetch_ids.append(event_id)
    matched = 0
    last_quota: dict[str, str] = listed.quota
    snapshot_timestamp = listed.data.get("timestamp") if isinstance(listed.data, dict) else None
    for event_id in fetch_ids:
        odds = adapter.fetch_historical_event_odds(event_id, as_of_utc, markets, region=region)
        last_quota = odds.quota
        if odds.status_code != 200 or odds.raw_payload_ref is None:
            unmatched.append(event_id)
            continue
        inner = unwrap_historical_payload(odds.data)
        event = inner if isinstance(inner, dict) else None
        if not isinstance(event, dict):
            unmatched.append(event_id)
            continue
        record = _try_match_event(event, schedule_records)
        if record is None:
            unmatched.append(event_id)
            continue
        matched += 1
        normalized = normalize_event_odds(
            event,
            game_id=record.game.game_id,
            raw_payload_ref=odds.raw_payload_ref,
            ingested_at_utc=now,
            source="odds_api_historical",
            available_at_utc=as_of_utc,
        )
        observations.extend(normalized.observations)
        dropped.extend(normalized.dropped)
    silver = observation_store.persist_normalized(observations, dropped)
    return HistoricalOddsIngestion(
        as_of_utc=ensure_utc(as_of_utc, "as_of_utc"),
        snapshot_timestamp=str(snapshot_timestamp) if snapshot_timestamp else None,
        requested_markets=markets,
        event_count=len(event_ids),
        matched_count=matched,
        unmatched_count=len(unmatched),
        observed_count=len(observations),
        write_result=silver.observations,
        unmatched_event_ids=tuple(unmatched),
        quota_header_names=tuple(sorted(last_quota)),
        regions=region,
        dropped_quote_count=len(dropped),
    )


def ingest_historical_period_series(
    adapter: TheOddsApi,
    schedules: dict[int, tuple[NflverseScheduleRecord, ...]],
    observation_store: ObservationStore,
    as_of_times: tuple[datetime, ...],
    *,
    region: str = "us",
) -> list[HistoricalOddsIngestion]:
    results: list[HistoricalOddsIngestion] = []
    for as_of in as_of_times:
        season = as_of.year if as_of.month >= 8 else as_of.year - 1
        records = schedules.get(season, ())
        results.append(
            ingest_historical_period_snapshot(
                adapter, records, observation_store, as_of, region=region
            )
        )
    return results
