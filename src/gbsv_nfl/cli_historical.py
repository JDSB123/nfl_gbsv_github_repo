"""CLI commands for historical odds backfill with quota estimation."""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any

import httpx
import typer

from gbsv_nfl.ingestion.odds_historical import ingest_historical_period_snapshot
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.providers.normalization import normalize_event_odds
from gbsv_nfl.providers.the_odds_api import (
    ADDITIONAL_MARKET_KEYS,
    FEATURED_MARKET_KEYS,
    TheOddsApi,
    unwrap_historical_payload,
)
from gbsv_nfl.settings import get_settings
from gbsv_nfl.storage.blob_sync import AzureBlobContainer
from gbsv_nfl.storage.historical_sync import (
    HISTORICAL_STORE_BLOB,
    HistoricalStoreBlobSync,
    HistoricalStoreSyncError,
)
from gbsv_nfl.storage.observations import HistoricalObservationStore, ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)
app = typer.Typer(no_args_is_help=True)

# Date when period/alternate markets became available in historical API
PERIOD_MARKETS_AVAILABLE_DATE = date(2023, 5, 3)

# Cadence presets
CADENCE_PRESETS = {
    "default": {"T-14d", "T-7d", "T-24h", "T-6h", "T-1h", "T-10m"},
    "hourly-last-48h": {
        "T-7d",
        "T-48h",
        "T-47h",
        "T-46h",
        "T-45h",
        "T-44h",
        "T-43h",
        "T-42h",
        "T-41h",
        "T-40h",
        "T-39h",
        "T-38h",
        "T-37h",
        "T-36h",
        "T-35h",
        "T-34h",
        "T-33h",
        "T-32h",
        "T-31h",
        "T-30h",
        "T-29h",
        "T-28h",
        "T-27h",
        "T-26h",
        "T-25h",
        "T-24h",
        "T-23h",
        "T-22h",
        "T-21h",
        "T-20h",
        "T-19h",
        "T-18h",
        "T-17h",
        "T-16h",
        "T-15h",
        "T-14h",
        "T-13h",
        "T-12h",
        "T-11h",
        "T-10h",
        "T-9h",
        "T-8h",
        "T-7h",
        "T-6h",
        "T-5h",
        "T-4h",
        "T-3h",
        "T-2h",
        "T-1h",
        "T-10m",
    },
}


@dataclass(frozen=True, slots=True)
class SnapshotRequest:
    """Single snapshot request with idempotency key."""

    timestamp_utc: datetime
    markets: tuple[str, ...]
    regions: str
    event_id: str | None = None  # None for sport-level, event_id for per-event
    kickoff_slot_utc: datetime | None = None  # For per-event: limit to this kickoff slot

    @property
    def idempotency_key(self) -> str:
        """Key for checking if this snapshot already exists in store."""
        markets_str = ",".join(sorted(self.markets))
        timestamp = self.timestamp_utc.isoformat()
        if self.event_id:
            return f"historical|event|{self.event_id}|{timestamp}|{markets_str}|{self.regions}"
        if self.kickoff_slot_utc is not None:
            # Slot-filtered per-event requests: two slots can share a snapshot instant,
            # and each must still be fetched (and resumed) independently.
            slot = self.kickoff_slot_utc.isoformat()
            return f"historical|slot|{slot}|{timestamp}|{markets_str}|{self.regions}"
        return f"historical|sport|{timestamp}|{markets_str}|{self.regions}"


@dataclass(frozen=True, slots=True)
class BackfillPlan:
    """Declarative historical backfill plan with quota estimation."""

    seasons: tuple[int, ...]
    regions: str
    sport_level_requests: tuple[SnapshotRequest, ...]
    per_event_requests: tuple[SnapshotRequest, ...]
    estimated_sport_level_cost: int
    estimated_per_event_cost: int
    estimated_total_cost: int
    cadence: str


def parse_cadence_spec(spec: str) -> set[str]:
    """Parse cadence like 'T-7d,T-24h,T-1h,T-10m' or preset name."""
    if spec in CADENCE_PRESETS:
        return CADENCE_PRESETS[spec]
    return {s.strip() for s in spec.split(",") if s.strip()}


def cadence_to_timedelta(spec: str) -> timedelta | None:
    """Convert T-7d, T-24h, T-10m to timedelta. Returns None for 'open'."""
    if spec == "open":
        return None  # Special marker for earliest snapshot
    if not spec.startswith("T-"):
        raise ValueError(f"Invalid cadence spec: {spec}")
    value_str = spec[2:-1]
    unit = spec[-1]
    try:
        value = int(value_str)
    except ValueError as err:
        raise ValueError(f"Invalid cadence value: {spec}") from err

    if unit == "d":
        return timedelta(days=value)
    if unit == "h":
        return timedelta(hours=value)
    if unit == "m":
        return timedelta(minutes=value)
    raise ValueError(f"Unknown cadence unit: {unit}")


def build_kickoff_anchored_snapshots(
    games: list[NflverseScheduleRecord],
    cadence_specs: set[str],
    regions: str,
) -> list[SnapshotRequest]:
    """Generate kickoff-anchored snapshots grouped by slot."""
    # Group games by kickoff time (same slot)
    slots: dict[datetime, list[NflverseScheduleRecord]] = defaultdict(list)
    for game in games:
        kickoff = game.game.scheduled_start_utc
        slots[kickoff].append(game)

    requests: list[SnapshotRequest] = []
    seen_keys: set[str] = set()

    def _add(request: SnapshotRequest) -> None:
        # Dedupe identical snapshot timestamps (same markets/regions) across slots.
        if request.idempotency_key in seen_keys:
            return
        seen_keys.add(request.idempotency_key)
        requests.append(request)

    for kickoff, _slot_games in slots.items():
        # Sort specs by timedelta descending
        sorted_specs = sorted(
            cadence_specs,
            key=lambda s: cadence_to_timedelta(s) or timedelta(days=999),
            reverse=True,
        )

        for spec in sorted_specs:
            delta = cadence_to_timedelta(spec)
            if delta is None:
                continue
            snapshot_time = kickoff - delta

            _add(
                SnapshotRequest(
                    timestamp_utc=snapshot_time,
                    markets=FEATURED_MARKET_KEYS,
                    regions=regions,
                )
            )

            # Add period + team_totals markets for snapshots >= 2023-05-03, T-14d + T-10m only
            if snapshot_time.date() >= PERIOD_MARKETS_AVAILABLE_DATE and spec in {
                "T-14d",
                "T-10m",
            }:
                _add(
                    SnapshotRequest(
                        timestamp_utc=snapshot_time,
                        markets=ADDITIONAL_MARKET_KEYS,
                        regions=regions,
                        kickoff_slot_utc=kickoff,
                    )
                )

    return requests


def build_backfill_plan(
    seasons: tuple[int, ...],
    regions: str,
    raw_store: RawObjectStore,
    cadence: str = "default",
    markets_scope: str = "all",
) -> BackfillPlan:
    """Build backfill plan with sport-level + selective per-event requests.

    ``markets_scope='main'`` limits the plan to sport-level h2h/spreads/totals;
    ``'all'`` adds per-event period + team-total markets.
    """
    _validate_markets_scope(markets_scope)
    region_list = [r.strip() for r in regions.split(",") if r.strip()]
    region_count = len(region_list)
    cadence_specs = parse_cadence_spec(cadence)

    all_games: list[NflverseScheduleRecord] = []
    for season in seasons:
        schedule = NflverseSchedules(raw_store).fetch(season)
        all_games.extend(schedule.records)

    requests = build_kickoff_anchored_snapshots(all_games, cadence_specs, regions)

    # Separate sport-level (main markets) from per-event (period markets)
    sport_level = [r for r in requests if r.markets == FEATURED_MARKET_KEYS]
    per_event = (
        [r for r in requests if r.markets != FEATURED_MARKET_KEYS] if markets_scope == "all" else []
    )

    # Sport-level cost: 10 * markets * regions per request
    sport_cost = len(sport_level) * 10 * len(FEATURED_MARKET_KEYS) * region_count

    # Per-event cost: 10 * markets * regions per event per request
    # Estimate average 16 games per snapshot
    per_event_cost = len(per_event) * 16 * 10 * len(ADDITIONAL_MARKET_KEYS) * region_count

    return BackfillPlan(
        seasons=seasons,
        regions=regions,
        sport_level_requests=tuple(sport_level),
        per_event_requests=tuple(per_event),
        estimated_sport_level_cost=sport_cost,
        estimated_per_event_cost=per_event_cost,
        estimated_total_cost=sport_cost + per_event_cost,
        cadence=cadence,
    )


MARKETS_SCOPES = ("main", "all")


def _validate_markets_scope(markets_scope: str) -> None:
    if markets_scope not in MARKETS_SCOPES:
        raise typer.BadParameter("markets_scope must be 'main' or 'all'")


def snapshot_exists(
    obs_store: HistoricalObservationStore | ObservationStore, request: SnapshotRequest
) -> bool:
    """Whether this exact request (timestamp, markets, regions) already completed.

    Backed by a completion ledger stored alongside the observations, so a resumed
    run skips finished snapshots without re-spending credits, while other
    snapshots on the same day (e.g. T-1h vs T-10m) are still fetched.
    """
    return obs_store.has_completed_snapshot(request.idempotency_key)


@app.command("estimate")
def estimate_backfill_quota(
    seasons: Annotated[str, typer.Option(help="Comma-separated seasons, e.g. '2020,2021,2022'")],
    regions: Annotated[str, typer.Option(help="Comma-separated regions")] = "us,eu",
    cadence: Annotated[str, typer.Option(help="Cadence preset or custom spec")] = "default",
    markets_scope: Annotated[
        str,
        typer.Option(help="Markets scope: 'main' (h2h/spreads/totals) or 'all' (+periods)"),
    ] = "all",
) -> None:
    """Estimate quota cost for historical backfill matching execute behavior."""
    _validate_markets_scope(markets_scope)
    settings = get_settings()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)

    season_list = tuple(int(s.strip()) for s in seasons.split(",") if s.strip())
    plan = build_backfill_plan(season_list, regions, raw_store, cadence, markets_scope)

    result = {
        "seasons": list(season_list),
        "regions": regions,
        "cadence": cadence,
        "markets_scope": markets_scope,
        "sport_level": {
            "requests": len(plan.sport_level_requests),
            "markets": list(FEATURED_MARKET_KEYS),
            "estimated_cost": plan.estimated_sport_level_cost,
        },
        "per_event_period_markets": {
            "requests": len(plan.per_event_requests),
            "markets": list(ADDITIONAL_MARKET_KEYS),
            "estimated_cost": plan.estimated_per_event_cost,
            "note": "Only for dates >= 2023-05-03, open + close snapshots",
        },
        "estimated_total_cost": plan.estimated_total_cost,
    }

    typer.echo(json.dumps(result, indent=2))


@app.command("execute")
def execute_backfill(
    seasons: Annotated[str, typer.Option(help="Comma-separated seasons")],
    regions: Annotated[str, typer.Option(help="Comma-separated regions")] = "us,eu",
    cadence: Annotated[str, typer.Option(help="Cadence preset or custom")] = "default",
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation")] = False,
    max_credits: Annotated[int, typer.Option(help="Hard cap on credits to spend")] = 1_000_000,
    local_only: Annotated[
        bool, typer.Option(help="Write to local store only, skip blob upload")
    ] = False,
    markets_scope: Annotated[
        str,
        typer.Option(help="Markets scope: 'main' (h2h/spreads/totals) or 'all' (+periods)"),
    ] = "all",
    sync_interval: Annotated[
        int,
        typer.Option(help="Persist to blob every N requests (0 = only at end)"),
    ] = 10,
) -> None:
    """Execute historical backfill with resumability and blob persistence.

    IMPORTANT: This command spends API quota. Use --yes and --max-credits carefully.
    Run 'estimate' first to preview costs.
    """
    _validate_markets_scope(markets_scope)
    settings = get_settings()
    if not settings.the_odds_api_key:
        typer.echo("THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)

    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    hist_store = HistoricalObservationStore(settings.gbsv_nfl_data_dir)
    season_list = tuple(int(s.strip()) for s in seasons.split(",") if s.strip())

    plan = build_backfill_plan(season_list, regions, raw_store, cadence, markets_scope)

    if not yes:
        prompt = (
            f"Execute backfill with estimated cost {plan.estimated_total_cost} "
            f"credits (max {max_credits})? "
        )
        typer.confirm(prompt, abort=True)

    # Lock + download the *historical* store only. The live
    # silver/odds_observations.sqlite3 is never downloaded or uploaded here.
    blob_sync: HistoricalStoreBlobSync | None = None
    if not local_only:
        typer.echo(f"Locking and downloading {HISTORICAL_STORE_BLOB} from blob...")
        try:
            blob_sync = HistoricalStoreBlobSync(
                AzureBlobContainer(require_managed_identity=False), hist_store.path
            )
            existed = blob_sync.open()
        except Exception as error:
            if blob_sync is not None:
                blob_sync.close()
            typer.echo(f"Failed to lock/download historical store: {error}", err=True)
            raise typer.Exit(5) from error
        typer.echo(
            f"Downloaded historical store to {hist_store.path}"
            if existed
            else "No historical store in blob yet; it will be created on first sync"
        )

    try:
        summary = _run_backfill_plan(
            plan,
            raw_store=raw_store,
            hist_store=hist_store,
            api_key=settings.the_odds_api_key.get_secret_value(),
            season_list=season_list,
            max_credits=max_credits,
            sync_interval=sync_interval,
            blob_sync=blob_sync,
        )
        if blob_sync is not None:
            typer.echo("Final sync to blob...")
            synced = blob_sync.sync()
            typer.echo(f"Synced {synced} bytes to {HISTORICAL_STORE_BLOB}")
    except HistoricalStoreSyncError as error:
        typer.echo(f"Failed to sync historical store: {error}", err=True)
        raise typer.Exit(6) from error
    except Exception:
        # Unexpected failure mid-run: keep paid-for progress (still ETag-guarded).
        if blob_sync is not None:
            try:
                blob_sync.sync()
                typer.echo("Synced partial progress before failing", err=True)
            except Exception as sync_error:
                typer.echo(f"Could not sync partial progress: {sync_error}", err=True)
        raise
    finally:
        if blob_sync is not None:
            blob_sync.close()

    typer.echo(
        json.dumps(
            {**summary, "markets_scope": markets_scope, "max_credits": max_credits},
            indent=2,
        )
    )


def _run_backfill_plan(
    plan: BackfillPlan,
    *,
    raw_store: RawObjectStore,
    hist_store: HistoricalObservationStore,
    api_key: str,
    season_list: tuple[int, ...],
    max_credits: int,
    sync_interval: int,
    blob_sync: HistoricalStoreBlobSync | None,
) -> dict[str, Any]:
    """Fetch and persist the plan into the historical store; returns a run summary."""

    def _sync_to_blob() -> None:
        if blob_sync is not None:
            synced = blob_sync.sync()
            typer.echo(f"Synced {synced} bytes to {HISTORICAL_STORE_BLOB}")

    adapter = TheOddsApi(api_key, raw_store)
    credits_spent = 0
    processed = 0
    skipped_existing = 0
    stopped_reason: str | None = None

    # Load schedules
    schedules = {
        season: NflverseSchedules(raw_store).fetch(season).records for season in season_list
    }

    # Process sport-level requests first
    for request in plan.sport_level_requests:
        if snapshot_exists(hist_store, request):
            skipped_existing += 1
            typer.echo(f"Skipping existing snapshot: {request.timestamp_utc.isoformat()}")
            continue

        estimated_cost = _estimated_sport_level_cost(request)
        if credits_spent + estimated_cost > max_credits:
            stopped_reason = "max_credits"
            typer.echo(
                f"Stopping: next request would exceed max_credits={max_credits} "
                f"(spent={credits_spent}, next~{estimated_cost})",
                err=True,
            )
            break

        try:
            response = adapter.fetch_historical_odds(
                request.timestamp_utc, markets=request.markets, region=request.regions
            )
            credits_spent += _extract_credits_used(response.quota) or estimated_cost

            # Persist observations
            events = unwrap_historical_payload(response.data)
            if (
                response.status_code == 200
                and isinstance(events, list)
                and response.raw_payload_ref
            ):
                season_year = (
                    request.timestamp_utc.year
                    if request.timestamp_utc.month >= 8
                    else request.timestamp_utc.year - 1
                )
                season_records = schedules.get(season_year, ())
                _persist_historical_events(
                    events,
                    season_records,
                    hist_store,
                    response.raw_payload_ref,
                    request.timestamp_utc,
                )
                hist_store.record_completed_snapshot(request.idempotency_key)

            processed += 1

            # Incremental sync every N requests (lease renewal runs in the background)
            if sync_interval > 0 and processed % sync_interval == 0:
                _sync_to_blob()

            remaining = response.quota.get("x-requests-remaining")
            if remaining and int(remaining) < 100:
                stopped_reason = "low_quota"
                typer.echo(f"Low quota: {remaining} remaining, pausing.", err=True)
                break

        except httpx.HTTPStatusError as error:
            typer.echo(f"HTTP error: {error.response.status_code}", err=True)
            if error.response.status_code in {401, 403, 429}:
                stopped_reason = f"http_{error.response.status_code}"
                break

    # Process per-event period market requests (empty when markets_scope == "main")
    for request in plan.per_event_requests if stopped_reason is None else ():
        if snapshot_exists(hist_store, request):
            skipped_existing += 1
            typer.echo(f"Skipping existing period snapshot: {request.timestamp_utc.isoformat()}")
            continue

        estimated_cost = _estimated_per_event_cost(request)
        if credits_spent + estimated_cost > max_credits:
            stopped_reason = "max_credits"
            typer.echo(
                f"Stopping: next request would exceed max_credits={max_credits} "
                f"(spent={credits_spent}, next~{estimated_cost})",
                err=True,
            )
            break

        try:
            season_year = (
                request.timestamp_utc.year
                if request.timestamp_utc.month >= 8
                else request.timestamp_utc.year - 1
            )
            season_records = schedules.get(season_year, ())

            # Filter to only games in this kickoff slot for per-event requests
            if request.kickoff_slot_utc:
                slot_records = tuple(
                    r
                    for r in season_records
                    if r.game.scheduled_start_utc == request.kickoff_slot_utc
                )
            else:
                slot_records = season_records

            ingest_historical_period_snapshot(
                adapter,
                slot_records,
                hist_store,
                request.timestamp_utc,
                markets=request.markets,
                region=request.regions,
            )
            # Per-event fan-out cost is not reported in aggregate; use the plan estimate.
            credits_spent += estimated_cost
            hist_store.record_completed_snapshot(request.idempotency_key)
            processed += 1

            # Incremental sync every N requests (lease renewal runs in the background)
            if sync_interval > 0 and processed % sync_interval == 0:
                _sync_to_blob()

        except httpx.HTTPStatusError as error:
            typer.echo(f"HTTP error: {error.response.status_code}", err=True)
            if error.response.status_code in {401, 403, 429}:
                stopped_reason = f"http_{error.response.status_code}"
                break

    return {
        "completed": stopped_reason is None,
        "stopped_reason": stopped_reason,
        "processed_snapshots": processed,
        "skipped_existing_snapshots": skipped_existing,
        "credits_spent": credits_spent,
    }


def _region_count(regions: str) -> int:
    return len([r for r in regions.split(",") if r.strip()])


def _estimated_sport_level_cost(request: SnapshotRequest) -> int:
    """Sport-level historical cost: 10 credits per market per region."""
    return 10 * len(request.markets) * _region_count(request.regions)


def _estimated_per_event_cost(request: SnapshotRequest) -> int:
    """Per-event historical cost estimate: ~16 events per snapshot."""
    return 16 * 10 * len(request.markets) * _region_count(request.regions)


def _persist_historical_events(
    events: list[Any],
    schedule_records: tuple[NflverseScheduleRecord, ...],
    hist_store: HistoricalObservationStore,
    raw_payload_ref: str,
    as_of_utc: datetime,
) -> None:
    """Helper to persist historical events to observation store.

    Quotes rejected by normalization (e.g. decimal price <= 1.0) are stored as
    dropped quotes rather than observations.
    """
    import logging

    from gbsv_nfl.canonical.teams import resolve_team
    from gbsv_nfl.domain.models import DroppedQuote, OddsObservation
    from gbsv_nfl.ingestion.odds_snapshot import (
        KICKOFF_MATCH_TOLERANCE,
        KICKOFF_MATCH_TOLERANCE_RELAXED,
    )

    logger = logging.getLogger(__name__)

    observations: list[OddsObservation] = []
    dropped: list[DroppedQuote] = []
    for event in events:
        if not isinstance(event, dict):
            continue

        # Match event to schedule
        try:
            home_team_id = resolve_team(str(event["home_team"])).team_id
            away_team_id = resolve_team(str(event["away_team"])).team_id
            kickoff = datetime.fromisoformat(
                str(event["commence_time"]).replace("Z", "+00:00")
            ).astimezone(UTC)
        except (KeyError, TypeError, ValueError) as error:
            # Log unmatched events
            event_id = event.get("id", "unknown")
            logger.warning(
                "Historical event skipped (parsing error): event_id=%s, reason=%s",
                event_id,
                str(error),
            )
            continue

        # Try strict tolerance first
        strict_matches = [
            r
            for r in schedule_records
            if r.game.home_team_id == home_team_id
            and r.game.away_team_id == away_team_id
            and abs(r.game.scheduled_start_utc - kickoff) <= KICKOFF_MATCH_TOLERANCE
        ]

        if len(strict_matches) == 1:
            matches = strict_matches
        else:
            # Try relaxed tolerance for same teams
            team_matches = [
                r
                for r in schedule_records
                if r.game.home_team_id == home_team_id
                and r.game.away_team_id == away_team_id
                and abs(r.game.scheduled_start_utc - kickoff) <= KICKOFF_MATCH_TOLERANCE_RELAXED
            ]

            if len(team_matches) == 1:
                offset = abs(team_matches[0].game.scheduled_start_utc - kickoff)
                logger.info(
                    "Historical event matched with relaxed kickoff tolerance: "
                    "game_id=%s, offset=%s",
                    team_matches[0].game.game_id,
                    offset,
                )
                matches = team_matches
            elif len(team_matches) > 1:
                # Pick the closest match
                closest = min(team_matches, key=lambda r: abs(r.game.scheduled_start_utc - kickoff))
                offset = abs(closest.game.scheduled_start_utc - kickoff)
                logger.info(
                    "Historical event matched to closest candidate with relaxed "
                    "tolerance: game_id=%s, offset=%s",
                    closest.game.game_id,
                    offset,
                )
                matches = [closest]
            else:
                matches = []

        if len(matches) != 1:
            # Log unmatched events
            event_id = event.get("id", "unknown")
            logger.warning(
                "Historical event skipped (no unique match): event_id=%s, home=%s, "
                "away=%s, commence_time=%s",
                event_id,
                home_team_id,
                away_team_id,
                event.get("commence_time", "unknown"),
            )
            continue

        normalized = normalize_event_odds(
            event,
            game_id=matches[0].game.game_id,
            raw_payload_ref=raw_payload_ref,
            ingested_at_utc=datetime.now(UTC),
            source="odds_api_historical",
            available_at_utc=as_of_utc,
        )
        observations.extend(normalized.observations)
        dropped.extend(normalized.dropped)

    if observations or dropped:
        hist_store.persist_normalized(observations, dropped)


def _extract_credits_used(quota: dict[str, str]) -> int:
    """Credits charged for a single response.

    ``x-requests-last`` is the cost of the last call; ``x-requests-used`` is the
    cumulative account total since the quota reset, so it is only a fallback.
    """
    used = quota.get("x-requests-last") or quota.get("x-requests-used")
    if used:
        try:
            return int(used)
        except ValueError:
            pass
    return 0


if __name__ == "__main__":
    app()
