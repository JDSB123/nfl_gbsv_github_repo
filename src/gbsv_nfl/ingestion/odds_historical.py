"""Persist historical Odds API featured snapshots without fabricating quotes."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from gbsv_nfl.canonical.bookmakers import HISTORICAL_REGIONS
from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.ingestion.odds_snapshot import KICKOFF_MATCH_TOLERANCE
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.normalization import normalize_event_odds
from gbsv_nfl.providers.the_odds_api import (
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


def ingest_historical_featured_snapshot(
    adapter: TheOddsApi,
    schedule_records: tuple[NflverseScheduleRecord, ...],
    observation_store: ObservationStore,
    as_of_utc: datetime,
    *,
    markets: tuple[str, ...] = FEATURED_MARKET_KEYS,
    ingested_at_utc: datetime | None = None,
    region: str = HISTORICAL_REGIONS,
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
        observations.extend(
            normalize_event_odds(
                event,
                game_id=record.game.game_id,
                raw_payload_ref=response.raw_payload_ref,
                ingested_at_utc=now,
            )
        )
    write_result = observation_store.persist(observations)
    return HistoricalOddsIngestion(
        as_of_utc=as_of_utc.astimezone(UTC),
        snapshot_timestamp=str(snapshot_timestamp) if snapshot_timestamp else None,
        requested_markets=markets,
        event_count=len(events),
        matched_count=matched,
        unmatched_count=len(unmatched),
        observed_count=len(observations),
        write_result=write_result,
        unmatched_event_ids=tuple(unmatched),
        quota_header_names=tuple(sorted(response.quota)),
        regions=region,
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
    return as_of_utc.astimezone(UTC).date()
