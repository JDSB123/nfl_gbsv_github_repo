"""Discoverable command-line entry point."""

import json
from typing import Annotated

import typer

from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.settings import get_settings
from gbsv_nfl.storage.raw import RawObjectStore

app = typer.Typer(no_args_is_help=True)
providers = typer.Typer(no_args_is_help=True)
ingest = typer.Typer(no_args_is_help=True)
app.add_typer(providers, name="providers")
app.add_typer(ingest, name="ingest")


@app.command()
def doctor() -> None:
    settings = get_settings()
    result = {
        "environment": settings.gbsv_nfl_env,
        "data_dir": str(settings.gbsv_nfl_data_dir),
        "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
        "providers": {
            "the_odds_api": "configured" if settings.the_odds_api_key else "not_configured",
            "virtual_crossing": (
                "configured" if settings.virtual_crossing_api_key else "not_configured"
            ),
        },
    }
    typer.echo(json.dumps(result, indent=2))


@providers.command("probe")
def probe_provider(
    provider: Annotated[str, typer.Option(help="Provider to probe")] = "the_odds_api",
) -> None:
    settings = get_settings()
    if provider != "the_odds_api":
        raise typer.BadParameter("only the_odds_api is implemented in this phase")
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)
    adapter = TheOddsApi(
        settings.the_odds_api_key.get_secret_value(), RawObjectStore(settings.gbsv_nfl_data_dir)
    )
    health = adapter.healthcheck()
    events = adapter.list_events()
    typer.echo(
        json.dumps(
            {
                "provider": provider,
                "health_status": health.status_code,
                "nfl_event_count": len(events.data),
                "quota_headers_present": sorted({*health.quota, *events.quota}),
            },
            indent=2,
        )
    )


@ingest.command("schedule")
def ingest_schedule(
    season: Annotated[int, typer.Option(min=1920, help="NFL season to ingest")],
) -> None:
    settings = get_settings()
    result = NflverseSchedules(RawObjectStore(settings.gbsv_nfl_data_dir)).fetch(season)
    typer.echo(
        json.dumps(
            {
                "provider": "nflverse",
                "season": season,
                "record_count": len(result.records),
                "neutral_site_count": sum(record.is_neutral_site for record in result.records),
                "venue_observation_count": len(result.records),
                "commit_sha": result.artifact.commit_sha,
                "source_sha256": result.artifact.sha256,
                "retrieved_at_utc": result.artifact.retrieved_at_utc.isoformat(),
                "raw_csv_ref": result.artifact.csv_ref.relative_path,
                "commit_metadata_ref": result.artifact.commit_metadata_ref.relative_path,
                "schedule_odds_treatment": "excluded_from_direct_quote_models",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
