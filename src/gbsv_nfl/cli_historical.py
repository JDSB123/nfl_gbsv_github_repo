"""CLI commands for historical odds backfill with quota estimation."""

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated, Any

import httpx
import typer

from gbsv_nfl.ingestion.odds_historical import (
    ingest_historical_period_snapshot,
    remaining_quota,
)
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.the_odds_api import (
    ADDITIONAL_MARKET_KEYS,
    DOCUMENTED_REQUEST_MARKET_KEYS,
    FEATURED_MARKET_KEYS,
    TheOddsApi,
    validate_regions,
)
from gbsv_nfl.settings import get_settings
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

app = typer.Typer(no_args_is_help=True)


@dataclass(frozen=True, slots=True)
class BackfillPlan:
    """Declarative historical backfill plan with quota estimation."""

    seasons: tuple[int, ...]
    regions: str
    start_date: date
    end_date: date
    snapshot_times_utc: tuple[time, ...]
    markets: tuple[str, ...]
    estimated_snapshots: int
    estimated_cost_per_snapshot: int
    estimated_total_cost: int
    dry_run: bool


def build_backfill_plan(
    seasons: tuple[int, ...],
    regions: str,
    start_date: date,
    end_date: date,
    snapshot_times: tuple[time, ...],
    markets: tuple[str, ...],
    dry_run: bool = True,
) -> BackfillPlan:
    """Build a resumable backfill plan with quota cost estimation."""
    region_list = [r.strip() for r in regions.split(",") if r.strip()]
    region_count = len(region_list)
    market_count = len(markets)
    
    days = (end_date - start_date).days + 1
    snapshots_per_day = len(snapshot_times)
    total_snapshots = days * snapshots_per_day
    
    # Historical odds cost: 10 * markets * regions per snapshot
    cost_per_snapshot = 10 * market_count * region_count
    total_cost = total_snapshots * cost_per_snapshot
    
    return BackfillPlan(
        seasons=seasons,
        regions=regions,
        start_date=start_date,
        end_date=end_date,
        snapshot_times_utc=snapshot_times,
        markets=markets,
        estimated_snapshots=total_snapshots,
        estimated_cost_per_snapshot=cost_per_snapshot,
        estimated_total_cost=total_cost,
        dry_run=dry_run,
    )


@app.command("estimate")
def estimate_backfill_quota(
    seasons: Annotated[str, typer.Option(help="Comma-separated seasons, e.g. '2020,2021,2022'")],
    start_date: Annotated[str, typer.Option(help="Start date YYYY-MM-DD")],
    end_date: Annotated[str, typer.Option(help="End date YYYY-MM-DD")],
    regions: Annotated[str, typer.Option(help="Comma-separated regions")] = "us,eu",
    snapshots_per_day: Annotated[int, typer.Option(min=1)] = 3,
) -> None:
    """Estimate quota cost for a historical backfill without executing."""
    season_list = tuple(int(s.strip()) for s in seasons.split(",") if s.strip())
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    
    # Default snapshot times: opening/pre-close/close
    default_times = (time(17, 0), time(17, 0), time(23, 59))[:snapshots_per_day]
    
    featured_plan = build_backfill_plan(
        season_list,
        regions,
        start,
        end,
        default_times,
        FEATURED_MARKET_KEYS,
        dry_run=True,
    )
    
    period_plan = build_backfill_plan(
        season_list,
        regions,
        start,
        end,
        default_times,
        ADDITIONAL_MARKET_KEYS,
        dry_run=True,
    )
    
    full_plan = build_backfill_plan(
        season_list,
        regions,
        start,
        end,
        default_times,
        DOCUMENTED_REQUEST_MARKET_KEYS,
        dry_run=True,
    )
    
    result = {
        "seasons": list(season_list),
        "window": {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "days": (end - start).days + 1,
        },
        "regions": regions,
        "snapshots_per_day": snapshots_per_day,
        "featured_only": {
            "markets": list(featured_plan.markets),
            "estimated_snapshots": featured_plan.estimated_snapshots,
            "cost_per_snapshot": featured_plan.estimated_cost_per_snapshot,
            "estimated_total_cost": featured_plan.estimated_total_cost,
        },
        "periods_only": {
            "markets": list(period_plan.markets),
            "estimated_snapshots": period_plan.estimated_snapshots,
            "cost_per_snapshot": period_plan.estimated_cost_per_snapshot,
            "estimated_total_cost": period_plan.estimated_total_cost,
        },
        "full_15_cell": {
            "markets": list(full_plan.markets),
            "estimated_snapshots": full_plan.estimated_snapshots,
            "cost_per_snapshot": full_plan.estimated_cost_per_snapshot,
            "estimated_total_cost": full_plan.estimated_total_cost,
        },
        "note": "Estimates assume sport-level historical odds; per-event fallback costs more",
    }
    
    typer.echo(json.dumps(result, indent=2))


@app.command("execute")
def execute_backfill(
    seasons: Annotated[str, typer.Option(help="Comma-separated seasons")],
    start_date: Annotated[str, typer.Option(help="Start date YYYY-MM-DD")],
    end_date: Annotated[str, typer.Option(help="End date YYYY-MM-DD")],
    regions: Annotated[str, typer.Option(help="Comma-separated regions")] = "us,eu",
    dry_run: Annotated[bool, typer.Option(help="Dry run without API calls")] = True,
    resume_from_date: Annotated[str | None, typer.Option(help="Resume from date")] = None,
) -> None:
    """Execute historical backfill with resumability and deduplication.
    
    IMPORTANT: This command spends API quota. Use --dry-run/--no-dry-run carefully.
    Default is dry-run=True for safety. Run 'estimate' first to preview costs.
    """
    if not dry_run:
        typer.confirm(
            "This will execute a paid historical backfill and spend API quota. Continue?",
            abort=True,
        )
    
    settings = get_settings()
    if not settings.the_odds_api_key:
        typer.echo("THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)
    
    season_list = tuple(int(s.strip()) for s in seasons.split(",") if s.strip())
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    resume_from = date.fromisoformat(resume_from_date) if resume_from_date else start
    
    try:
        validated_regions = validate_regions(regions)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    
    if dry_run:
        typer.echo(json.dumps({
            "dry_run": True,
            "seasons": list(season_list),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "resume_from_date": resume_from.isoformat(),
            "regions": validated_regions,
            "note": "No API calls made in dry-run mode",
        }, indent=2))
        return
    
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    obs_store = ObservationStore(settings.gbsv_nfl_data_dir)
    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
    
    # Load all season schedules upfront
    schedules = {
        season: NflverseSchedules(raw_store).fetch(season).records
        for season in season_list
    }
    
    results: list[dict[str, Any]] = []
    current_date = resume_from
    
    while current_date <= end:
        season = current_date.year if current_date.month >= 8 else current_date.year - 1
        if season not in schedules:
            typer.echo(f"Skipping {current_date}: season {season} not in backfill scope", err=True)
            current_date += timedelta(days=1)
            continue
        
        # Three snapshots per day: opening, pre-close, close
        for snapshot_time in (time(17, 0), time(21, 0), time(23, 59)):
            snapshot_utc = datetime.combine(current_date, snapshot_time, tzinfo=UTC)
            
            try:
                # Featured markets first
                featured_result = adapter.fetch_historical_odds(
                    snapshot_utc, markets=FEATURED_MARKET_KEYS, region=validated_regions
                )
                
                # Then period markets
                period_result = ingest_historical_period_snapshot(
                    adapter,
                    schedules[season],
                    obs_store,
                    snapshot_utc,
                    markets=ADDITIONAL_MARKET_KEYS,
                    region=validated_regions,
                )
                
                results.append({
                    "snapshot_utc": snapshot_utc.isoformat(),
                    "season": season,
                    "featured_status": featured_result.status_code,
                    "period_inserted": period_result.write_result.inserted_count,
                    "period_duplicates": period_result.write_result.duplicate_count,
                })
                
                quota_rem = remaining_quota(featured_result.quota)
                if quota_rem is not None and quota_rem < 100:
                    typer.echo(
                        f"Low quota warning: {quota_rem} requests remaining. Pausing backfill.",
                        err=True,
                    )
                    break
                
            except httpx.HTTPStatusError as error:
                typer.echo(
                    f"HTTP error at {snapshot_utc.isoformat()}: {error.response.status_code}",
                    err=True,
                )
                if error.response.status_code in {401, 403, 429}:
                    break
        
        current_date += timedelta(days=1)
    
    typer.echo(json.dumps({
        "completed": True,
        "processed_snapshots": len(results),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    app()
