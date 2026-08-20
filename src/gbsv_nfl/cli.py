
"""Discoverable command-line entry point."""

import json
from datetime import date
from typing import Annotated

import typer

from gbsv_nfl.cli_models import models_app
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date
from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshot
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.settings import get_settings
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

app = typer.Typer(no_args_is_help=True)
providers = typer.Typer(no_args_is_help=True)
ingest = typer.Typer(no_args_is_help=True)
reports = typer.Typer(no_args_is_help=True)
app.add_typer(providers, name="providers")
app.add_typer(ingest, name="ingest")
app.add_typer(reports, name="reports")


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
    if provider == "the_odds_api":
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
    elif provider == "virtual_crossing":
        if (
            not settings.virtual_crossing_api_key
            or not settings.virtual_crossing_api_key.get_secret_value()
        ):
            typer.echo("UNAVAILABLE: VIRTUAL_CROSSING_API_KEY is not configured", err=True)
            raise typer.Exit(2)
        from datetime import UTC, datetime, timedelta

        from gbsv_nfl.canonical.venues import resolve_venue
        from gbsv_nfl.providers.virtual_crossing import VirtualCrossing, normalize_weather_response

        adapter_vc = VirtualCrossing(
            settings.virtual_crossing_api_key.get_secret_value(),
            RawObjectStore(settings.gbsv_nfl_data_dir),
        )
        # Select one outdoor (M&T Bank) and one retractable (Mercedes-Benz)
        venues_to_probe = ["BAL00", "ATL97"]
        start = datetime.now(UTC)
        end = start + timedelta(hours=24)

        from typing import Any

        results: list[dict[str, Any]] = []
        for v in venues_to_probe:
            venue = resolve_venue(v)
            if not venue.latitude or not venue.longitude:
                results.append({"venue": v, "status": "blocked for missing coordinates"})
                continue

            resp = adapter_vc.fetch_hourly(venue.latitude, venue.longitude, start, end)
            if resp.status_code == 200:
                obs = normalize_weather_response(
                    venue.venue_id, resp.data, resp.raw_payload_ref or ""
                )
                results.append(
                    {
                        "venue": v,
                        "status": "live-ok",
                        "observations": len(obs),
                        "sample": {"temp": obs[0].temp, "conditions": obs[0].conditions}
                        if obs
                        else None,
                    }
                )
            else:
                results.append({"venue": v, "status": f"failed: {resp.status_code}"})

        typer.echo(json.dumps({"provider": provider, "results": results}, indent=2))
    else:
        raise typer.BadParameter("only the_odds_api and virtual_crossing are implemented")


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


@ingest.command("odds-snapshot")
def ingest_odds_snapshot(
    season: Annotated[
        int, typer.Option(min=1920, help="NFL season for canonical schedule matching")
    ],
) -> None:
    """Capture one next upcoming, directly quoted Odds API event snapshot."""
    settings = get_settings()
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    schedule = NflverseSchedules(raw_store).fetch(season)
    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
    result = capture_next_odds_snapshot(
        adapter,
        schedule.records,
        ObservationStore(settings.gbsv_nfl_data_dir),
    )
    typer.echo(
        json.dumps(
            {
                "game_id": result.game_id,
                "provider_event_id": result.provider_event_id,
                "requested_market_keys": result.requested_market_keys,
                "observed_count": result.observed_count,
                "inserted_count": result.write_result.inserted_count,
                "duplicate_count": result.write_result.duplicate_count,
                "provider_quote_dates": [
                    value.isoformat() for value in result.provider_quote_dates
                ],
                "quota_headers_present": result.quota_header_names,
            },
            indent=2,
        )
    )


@reports.command("coverage")
def coverage_report(
    provider_timestamp_date: Annotated[
        str, typer.Option("--date", help="UTC provider quote date in YYYY-MM-DD format")
    ],
) -> None:
    """Emit a complete, machine-readable 15-cell report for stored observations."""
    try:
        observation_date = date.fromisoformat(provider_timestamp_date)
    except ValueError as error:
        raise typer.BadParameter("date must use YYYY-MM-DD") from error
    settings = get_settings()
    observations = ObservationStore(settings.gbsv_nfl_data_dir).for_provider_timestamp_date(
        observation_date.isoformat()
    )
    result = coverage_by_event_book_date(observations)
    typer.echo(
        json.dumps(
            {
                "provider_timestamp_date": observation_date.isoformat(),
                "report_count": len(result),
                "reports": [
                    {
                        "game_id": report.game_id,
                        "provider": report.provider,
                        "bookmaker": report.bookmaker,
                        "provider_timestamp_date": report.provider_timestamp_date.isoformat(),
                        "quoted_cell_count": report.quoted_cell_count,
                        "cells": [
                            {
                                "segment": row.segment,
                                "market": row.market,
                                "quote_count": row.quote_count,
                            }
                            for row in report.rows
                        ],
                    }
                    for report in result
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()


@reports.command("freshness")
def freshness_report(
    provider_timestamp_date: Annotated[
        str | None, typer.Option("--date", help="UTC provider quote date")
    ] = None,
) -> None:
    """Emit a machine-readable freshness report for stored observations."""
    from datetime import UTC, datetime

    if not provider_timestamp_date:
        provider_timestamp_date = datetime.now(UTC).date().isoformat()

    try:
        observation_date = date.fromisoformat(provider_timestamp_date)
    except ValueError as error:
        raise typer.BadParameter("date must use YYYY-MM-DD") from error

    settings = get_settings()
    observations = ObservationStore(settings.gbsv_nfl_data_dir).for_provider_timestamp_date(
        observation_date.isoformat()
    )

    from gbsv_nfl.evaluation.coverage import generate_freshness_report

    # Hardcode provider 'the_odds_api' since that's what we ingest in this phase
    report = generate_freshness_report(
        observations, provider="the_odds_api", date_str=observation_date.isoformat()
    )
    import dataclasses

    typer.echo(json.dumps(dataclasses.asdict(report), indent=2))




app.add_typer(models_app, name="models")
