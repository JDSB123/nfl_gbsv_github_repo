"""Discoverable command-line entry point."""

import json
from datetime import UTC, date, datetime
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
pipeline = typer.Typer(no_args_is_help=True)
reports = typer.Typer(no_args_is_help=True)
app.add_typer(providers, name="providers")
app.add_typer(ingest, name="ingest")
app.add_typer(pipeline, name="pipeline")
app.add_typer(reports, name="reports")
app.add_typer(models_app, name="models")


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
    historical: Annotated[
        bool, typer.Option(help="Probe historical Odds API entitlement")
    ] = False,
    as_of: Annotated[
        str | None, typer.Option(help="UTC timestamp YYYY-MM-DDTHH:MM:SSZ for historical")
    ] = None,
    books: Annotated[
        bool, typer.Option(help="Probe live us,eu bookmakers on one upcoming event")
    ] = False,
    historical_additional: Annotated[
        bool, typer.Option(help="Probe historical period/team-total event odds once")
    ] = False,
) -> None:
    settings = get_settings()
    if provider == "the_odds_api":
        if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
            typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
            raise typer.Exit(2)
        adapter = TheOddsApi(
            settings.the_odds_api_key.get_secret_value(), RawObjectStore(settings.gbsv_nfl_data_dir)
        )
        if historical:
            snapshot = (
                datetime.fromisoformat(as_of.replace("Z", "+00:00"))
                if as_of
                else datetime(2025, 12, 7, 17, 0, tzinfo=UTC)
            )
            payload = adapter.probe_historical_entitlement(snapshot)
            typer.echo(json.dumps(payload, indent=2))
            return
        if historical_additional:
            snapshot = (
                datetime.fromisoformat(as_of.replace("Z", "+00:00"))
                if as_of
                else datetime(2025, 12, 7, 17, 0, tzinfo=UTC)
            )
            payload = adapter.probe_historical_additional_markets(snapshot)
            typer.echo(json.dumps(payload, indent=2))
            return
        if books:
            payload = adapter.probe_live_books()
            typer.echo(json.dumps(payload, indent=2))
            return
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
        from datetime import timedelta

        from gbsv_nfl.canonical.venues import resolve_venue
        from gbsv_nfl.providers.virtual_crossing import VirtualCrossing, normalize_weather_response

        adapter_vc = VirtualCrossing(
            settings.virtual_crossing_api_key.get_secret_value(),
            RawObjectStore(settings.gbsv_nfl_data_dir),
        )
        venues_to_probe = ["BAL00", "ATL97"]
        start = datetime.now(UTC)
        end = start + timedelta(hours=24)
        from typing import Any

        results: list[dict[str, Any]] = []
        for venue_id in venues_to_probe:
            venue = resolve_venue(venue_id)
            if not venue.latitude or not venue.longitude:
                results.append({"venue": venue_id, "status": "blocked for missing coordinates"})
                continue
            resp = adapter_vc.fetch_hourly(venue.latitude, venue.longitude, start, end)
            if resp.status_code == 200:
                obs = normalize_weather_response(
                    venue.venue_id, resp.data, resp.raw_payload_ref or ""
                )
                results.append(
                    {
                        "venue": venue_id,
                        "status": "live-ok",
                        "observations": len(obs),
                        "sample": {"temp": obs[0].temp, "conditions": obs[0].conditions}
                        if obs
                        else None,
                    }
                )
            else:
                results.append({"venue": venue_id, "status": f"failed: {resp.status_code}"})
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


@ingest.command("pbp")
def ingest_pbp(
    season: Annotated[int, typer.Option(min=1999, help="NFL season whose PBP labels to ingest")],
) -> None:
    """Extract 1Q/1H scores from nflverse play-by-play. Labels only."""
    settings = get_settings()
    from gbsv_nfl.providers.nflverse_pbp import NflversePlayByPlay

    records = NflversePlayByPlay(RawObjectStore(settings.gbsv_nfl_data_dir)).fetch(season)
    complete_1h = sum(
        record.home_score_1h is not None and record.away_score_1h is not None for record in records
    )
    complete_1q = sum(
        record.home_score_1q is not None and record.away_score_1q is not None for record in records
    )
    typer.echo(
        json.dumps(
            {
                "provider": "nflverse_pbp",
                "season": season,
                "game_count": len(records),
                "complete_1q_count": complete_1q,
                "complete_1h_count": complete_1h,
                "label_use": "period_markets_only",
                "feature_use": "forbidden",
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


@ingest.command("odds-historical")
def ingest_odds_historical(
    season: Annotated[int, typer.Option(min=1920, help="Season used for canonical matching")],
    as_of: Annotated[str, typer.Option(help="UTC snapshot time YYYY-MM-DDTHH:MM:SSZ")],
    max_snapshots: Annotated[int, typer.Option(min=1, max=5, help="Safety cap")] = 1,
    regions: Annotated[str, typer.Option(help="Odds API regions, e.g. us or us,eu")] = "us,eu",
) -> None:
    """Ingest one historical featured-markets snapshot if the subscription allows it."""
    del max_snapshots
    settings = get_settings()
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)
    try:
        as_of_utc = datetime.fromisoformat(as_of.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError as error:
        raise typer.BadParameter("as-of must be UTC ISO-8601") from error
    from gbsv_nfl.ingestion.odds_historical import ingest_historical_featured_snapshot

    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
    schedule = NflverseSchedules(raw_store).fetch(season)
    result = ingest_historical_featured_snapshot(
        adapter,
        schedule.records,
        ObservationStore(settings.gbsv_nfl_data_dir),
        as_of_utc,
        region=regions,
    )
    typer.echo(
        json.dumps(
            {
                "as_of_utc": result.as_of_utc.isoformat(),
                "snapshot_timestamp": result.snapshot_timestamp,
                "requested_markets": list(result.requested_markets),
                "regions": result.regions,
                "event_count": result.event_count,
                "matched_count": result.matched_count,
                "unmatched_count": result.unmatched_count,
                "observed_count": result.observed_count,
                "inserted_count": result.write_result.inserted_count,
                "duplicate_count": result.write_result.duplicate_count,
                "quota_headers_present": list(result.quota_header_names),
            },
            indent=2,
        )
    )


@ingest.command("odds-historical-period")
def ingest_odds_historical_period(
    regions: Annotated[str, typer.Option(help="Odds API regions, us only by default")] = "us",
) -> None:
    """Ingest 1Q/1H/team-total historical quotes for the locked Sunday+Thursday stamps."""
    settings = get_settings()
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)
    from gbsv_nfl.ingestion.odds_historical import (
        default_historical_as_of_times,
        default_historical_open_as_of_times,
        ingest_historical_period_series,
    )

    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
    as_of_times = default_historical_open_as_of_times() + default_historical_as_of_times()
    seasons = sorted({stamp.year if stamp.month >= 8 else stamp.year - 1 for stamp in as_of_times})
    schedules = {season: NflverseSchedules(raw_store).fetch(season).records for season in seasons}
    results = ingest_historical_period_series(
        adapter,
        schedules,
        ObservationStore(settings.gbsv_nfl_data_dir),
        as_of_times,
        region=regions,
    )
    typer.echo(
        json.dumps(
            [
                {
                    "as_of_utc": item.as_of_utc.isoformat(),
                    "snapshot_timestamp": item.snapshot_timestamp,
                    "requested_markets": list(item.requested_markets),
                    "regions": item.regions,
                    "event_count": item.event_count,
                    "matched_count": item.matched_count,
                    "unmatched_count": item.unmatched_count,
                    "observed_count": item.observed_count,
                    "inserted_count": item.write_result.inserted_count,
                    "duplicate_count": item.write_result.duplicate_count,
                }
                for item in results
            ],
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


@reports.command("freshness")
def freshness_report(
    provider_timestamp_date: Annotated[
        str | None, typer.Option("--date", help="UTC provider quote date")
    ] = None,
) -> None:
    """Emit a machine-readable freshness report for stored observations."""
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
    import dataclasses

    from gbsv_nfl.evaluation.coverage import generate_freshness_report

    report = generate_freshness_report(
        observations, provider="the_odds_api", date_str=observation_date.isoformat()
    )
    typer.echo(json.dumps(dataclasses.asdict(report), indent=2))


@pipeline.command("weekly-dry-run")
def weekly_dry_run(season: Annotated[int, typer.Option(help="Season to dry-run")]) -> None:
    """Run the local weekly pipeline for dry-run testing."""
    from contextlib import suppress
    from datetime import timedelta

    from gbsv_nfl.canonical.venues import resolve_venue
    from gbsv_nfl.domain.models import GameStatus
    from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshot
    from gbsv_nfl.models.baseline import build_dataset, walk_forward_train_predict
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.providers.the_odds_api import TheOddsApi
    from gbsv_nfl.providers.virtual_crossing import VirtualCrossing

    settings = get_settings()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    obs_store = ObservationStore(settings.gbsv_nfl_data_dir)
    schedule = NflverseSchedules(raw_store).fetch(season)
    if settings.the_odds_api_key and settings.the_odds_api_key.get_secret_value():
        adapter_odds = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
        capture_next_odds_snapshot(adapter_odds, schedule.records, obs_store)
    if settings.virtual_crossing_api_key and settings.virtual_crossing_api_key.get_secret_value():
        adapter_vc = VirtualCrossing(
            settings.virtual_crossing_api_key.get_secret_value(), raw_store
        )
        weather_count = 0
        for record in schedule.records:
            if record.game.status != GameStatus.SCHEDULED:
                continue
            venue = resolve_venue(record.venue_observation.venue_id)
            if not venue.latitude or not venue.longitude:
                continue
            start = record.game.scheduled_start_utc - timedelta(hours=1)
            end = record.game.scheduled_start_utc + timedelta(hours=4)
            with suppress(Exception):
                adapter_vc.fetch_hourly(venue.latitude, venue.longitude, start, end)
            weather_count += 1
            if weather_count >= 3:
                break
    frame = build_dataset(settings.gbsv_nfl_data_dir, season)
    preds = walk_forward_train_predict(frame, "home_win")
    for prediction in preds:
        prediction.setdefault("model_quality", "walk_forward_logistic_stub")
        prediction.setdefault("clv", None)
    today_str = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = settings.gbsv_nfl_data_dir / "pipeline" / today_str
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.json", "w", encoding="utf-8") as handle:
        json.dump(preds, handle, indent=2)
    frame.to_json(out_dir / "features.json", orient="records", indent=2)
    typer.echo(f"Pipeline dry-run complete for season {season}")


@pipeline.command("live-dry-run")
def live_dry_run(
    season: Annotated[int, typer.Option(help="Season to run")],
    capture_limit: Annotated[int, typer.Option(min=0, max=3, help="Paid odds captures")] = 1,
) -> None:
    """Produce 15-cell states, CSV, and HTML for upcoming games."""
    from gbsv_nfl.pipeline.live import result_dict, run_live_dry_run

    settings = get_settings()
    result = run_live_dry_run(settings, season, capture_limit=capture_limit)
    typer.echo(json.dumps(result_dict(result), indent=2))


@pipeline.command("board")
def prediction_board(
    season: Annotated[int, typer.Option(help="Season to run")],
    capture_limit: Annotated[int, typer.Option(min=0, max=3, help="Paid odds captures")] = 0,
) -> None:
    """Write the versioned 15-cell prediction board. Decision is PASS."""
    from dataclasses import asdict

    from gbsv_nfl.pipeline.board import run_prediction_board

    settings = get_settings()
    result = run_prediction_board(settings, season, capture_limit=capture_limit)
    typer.echo(json.dumps(asdict(result), indent=2))


@pipeline.command("grade")
def grade_board_cmd(
    board: Annotated[str, typer.Option(help="Path to board.json")],
    fg_home: Annotated[int | None, typer.Option(help="Full-game home score")] = None,
    fg_away: Annotated[int | None, typer.Option(help="Full-game away score")] = None,
    h1_home: Annotated[int | None, typer.Option(help="First-half home score")] = None,
    h1_away: Annotated[int | None, typer.Option(help="First-half away score")] = None,
    q1_home: Annotated[int | None, typer.Option(help="First-quarter home score")] = None,
    q1_away: Annotated[int | None, typer.Option(help="First-quarter away score")] = None,
    void: Annotated[bool, typer.Option(help="Mark the game void")] = False,
    game_id: Annotated[str | None, typer.Option(help="Grade one game_id from the board")] = None,
) -> None:
    """Grade every cell on a saved board. Missing period scores stay UNGRADED."""
    from pathlib import Path

    from gbsv_nfl.evaluation.predictions import PredictionCell
    from gbsv_nfl.pipeline.board import grade_prediction_board

    payload = json.loads(Path(board).read_text(encoding="utf-8"))
    games = payload.get("games", [])
    if game_id:
        games = [item for item in games if item.get("game", {}).get("game_id") == game_id]
    if not games:
        raise typer.BadParameter("board has no matching games")
    all_grades: list[dict[str, object]] = []
    for item in games:
        cells = tuple(PredictionCell.model_validate(cell) for cell in item["cells"])
        grades = grade_prediction_board(
            cells,
            fg_home=fg_home,
            fg_away=fg_away,
            h1_home=h1_home,
            h1_away=h1_away,
            q1_home=q1_home,
            q1_away=q1_away,
            void=void,
        )
        all_grades.extend(grade.model_dump(mode="json") for grade in grades)
    typer.echo(json.dumps({"graded_cells": len(all_grades), "grades": all_grades}, indent=2))


@reports.command("coverage-matrix")
def coverage_matrix_report() -> None:
    """Book-by-cell coverage. Union across books is reported separately."""
    from gbsv_nfl.evaluation.coverage_matrix import build_coverage_matrix, matrix_dict

    settings = get_settings()
    observations = ObservationStore(settings.gbsv_nfl_data_dir).all()
    typer.echo(json.dumps(matrix_dict(build_coverage_matrix(observations)), indent=2))


if __name__ == "__main__":
    app()
