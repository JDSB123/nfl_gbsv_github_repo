"""Discoverable command-line entry point."""

import json
from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Annotated

import httpx
import typer

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.cli_models import models_app
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date
from gbsv_nfl.evaluation.picks import (
    DEFAULT_LOOKAHEAD_HOURS,
    build_today_pick_card,
    write_today_pick_card,
)
from gbsv_nfl.evaluation.readiness import ReadinessThresholds, evaluate_readiness
from gbsv_nfl.ingestion.odds_snapshot import capture_upcoming_odds_snapshots
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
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
    max_events: Annotated[
        int | None,
        typer.Option(min=1, help="Maximum upcoming events to capture; default captures all."),
    ] = None,
    detail_event_limit: Annotated[
        int,
        typer.Option(min=0, help="Maximum event-level detail calls for segmented markets."),
    ] = 5,
) -> None:
    """Capture one next upcoming, directly quoted Odds API event snapshot."""
    settings = get_settings()
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    schedule = NflverseSchedules(raw_store).fetch(season)
    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
    result = capture_upcoming_odds_snapshots(
        adapter,
        schedule.records,
        ObservationStore(settings.gbsv_nfl_data_dir),
        max_events=max_events,
        detail_event_limit=detail_event_limit,
    )
    typer.echo(
        json.dumps(
            {
                "selected_event_count": result.selected_event_count,
                "matched_event_count": result.matched_event_count,
                "missing_odds_event_count": result.missing_odds_event_count,
                "requested_market_keys": result.requested_market_keys,
                "observed_count": result.observed_count,
                "inserted_count": result.inserted_count,
                "duplicate_count": result.duplicate_count,
                "provider_quote_dates": [
                    value.isoformat() for value in result.provider_quote_dates
                ],
                "quota_headers_present": result.quota_header_names,
            },
            indent=2,
        )
    )


@ingest.command("odds-history-backfill")
def ingest_odds_history_backfill(
    season: Annotated[int, typer.Option(min=1920, help="NFL season for schedule matching")],
    start_date: Annotated[str, typer.Option(help="UTC date YYYY-MM-DD inclusive")],
    end_date: Annotated[str, typer.Option(help="UTC date YYYY-MM-DD inclusive")],
    max_events_per_day: Annotated[int, typer.Option(min=1, help="Max matched events/day")] = 16,
) -> None:
    """Backfill historical event odds in a bounded UTC date window."""
    settings = get_settings()
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)

    try:
        start_day = date.fromisoformat(start_date)
        end_day = date.fromisoformat(end_date)
    except ValueError as error:
        raise typer.BadParameter("start-date and end-date must use YYYY-MM-DD") from error
    if end_day < start_day:
        raise typer.BadParameter("end-date must be on or after start-date")

    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    observation_store = ObservationStore(settings.gbsv_nfl_data_dir)
    schedule = NflverseSchedules(raw_store).fetch(season)
    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)

    total_observed = 0
    total_inserted = 0
    total_duplicates = 0
    processed_days: list[dict[str, object]] = []
    blocked_days: list[dict[str, object]] = []

    day = start_day
    while day <= end_day:
        snapshot_utc = datetime.combine(day, time(23, 59), tzinfo=UTC)
        try:
            events_response = adapter.list_historical_events(snapshot_utc)
        except httpx.HTTPStatusError as error:
            blocked_days.append(
                {
                    "date": day.isoformat(),
                    "status_code": error.response.status_code,
                    "reason": "historical_events_request_failed",
                }
            )
            day += timedelta(days=1)
            continue

        events_payload = events_response.data if isinstance(events_response.data, list) else []
        matched = _match_events_to_schedule(events_payload, schedule.records)[:max_events_per_day]
        day_observed = 0
        day_inserted = 0
        day_duplicates = 0

        for event_payload, record in matched:
            try:
                event_id = _required_string(event_payload, "id")
                odds_response = adapter.fetch_historical_event_odds(
                    event_id,
                    (
                        "spreads_q1",
                        "totals_q1",
                        "h2h_q1",
                        "team_totals_q1",
                        "spreads_h1",
                        "totals_h1",
                        "h2h_h1",
                        "team_totals_h1",
                        "spreads",
                        "totals",
                        "h2h",
                        "team_totals",
                    ),
                    snapshot_utc,
                )
            except httpx.HTTPStatusError:
                continue

            if not isinstance(odds_response.data, dict) or odds_response.raw_payload_ref is None:
                continue

            from gbsv_nfl.providers.normalization import normalize_event_odds

            observations = normalize_event_odds(
                odds_response.data,
                game_id=record.game.game_id,
                raw_payload_ref=odds_response.raw_payload_ref,
                ingested_at_utc=datetime.now(UTC),
            )
            if not observations:
                continue
            write_result = observation_store.persist(observations)
            day_observed += len(observations)
            day_inserted += write_result.inserted_count
            day_duplicates += write_result.duplicate_count

        processed_days.append(
            {
                "date": day.isoformat(),
                "matched_events": len(matched),
                "observed_count": day_observed,
                "inserted_count": day_inserted,
                "duplicate_count": day_duplicates,
            }
        )
        total_observed += day_observed
        total_inserted += day_inserted
        total_duplicates += day_duplicates
        day += timedelta(days=1)

    result = {
        "season": season,
        "window_start": start_day.isoformat(),
        "window_end": end_day.isoformat(),
        "processed_days": processed_days,
        "blocked_days": blocked_days,
        "totals": {
            "observed_count": total_observed,
            "inserted_count": total_inserted,
            "duplicate_count": total_duplicates,
        },
    }
    _write_readiness_artifact(settings.gbsv_nfl_data_dir, "historical_backfill", result)
    typer.echo(json.dumps(result, indent=2))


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


@reports.command("picks-today")
def picks_today_report(
    season: Annotated[int, typer.Option(min=1920, help="NFL season to evaluate")],
    lookahead_hours: Annotated[
        int, typer.Option(min=1, help="Hours ahead from now to include on the card")
    ] = DEFAULT_LOOKAHEAD_HOURS,
    write_artifact: Annotated[
        bool,
        typer.Option(
            "--write-artifact/--no-write-artifact",
            help="Persist the card under data/picks.",
        ),
    ] = False,
) -> None:
    settings = get_settings()
    result = (
        write_today_pick_card(
            settings.gbsv_nfl_data_dir,
            season=season,
            lookahead_hours=lookahead_hours,
        )
        if write_artifact
        else build_today_pick_card(
            settings.gbsv_nfl_data_dir,
            season=season,
            lookahead_hours=lookahead_hours,
        )
    )
    payload = dict(result.payload)
    if result.artifact_path is not None:
        payload["artifact_path"] = str(result.artifact_path)
    typer.echo(json.dumps(payload, indent=2, allow_nan=False))


@reports.command("readiness")
def readiness_report(
    min_games_covered_today: Annotated[
        int, typer.Option(min=1, help="Minimum games with same-day observations.")
    ] = 4,
    min_full_15_groups_today: Annotated[
        int,
        typer.Option(min=0, help="Minimum event-book groups with all 15 quoted cells."),
    ] = 1,
    max_observation_age_hours: Annotated[
        int, typer.Option(min=1, help="Maximum allowed age for latest observation.")
    ] = 8,
    fail_on_blockers: Annotated[
        bool,
        typer.Option(
            "--fail-on-blockers/--no-fail-on-blockers",
            help="Exit non-zero when not ready.",
        ),
    ] = False,
    from_artifact: Annotated[
        Path | None,
        typer.Option(
            "--from-artifact",
            help="Validate readiness from a machine-readable readiness artifact.",
        ),
    ] = None,
    latest_artifact: Annotated[
        bool,
        typer.Option(
            "--latest-artifact/--no-latest-artifact",
            help="Validate the newest docs/audits/readiness/readiness_report artifact.",
        ),
    ] = False,
    max_artifact_age_hours: Annotated[
        int,
        typer.Option(min=1, help="Maximum allowed age for artifact-backed readiness."),
    ] = 24,
) -> None:
    if from_artifact is not None or latest_artifact:
        artifact_path = from_artifact or _latest_readiness_artifact()
        payload = _load_readiness_artifact(artifact_path, max_artifact_age_hours)
        typer.echo(json.dumps(payload, indent=2))
        if fail_on_blockers and not payload.get("ready"):
            raise typer.Exit(1)
        return

    settings = get_settings()
    report = evaluate_readiness(
        settings.gbsv_nfl_data_dir,
        thresholds=ReadinessThresholds(
            min_games_covered_today=min_games_covered_today,
            min_full_15_groups_today=min_full_15_groups_today,
            max_observation_age_hours=max_observation_age_hours,
        ),
    )
    payload = {
        "ready": report.ready,
        "generated_at_utc": report.generated_at_utc,
        "quote_date_utc": report.quote_date_utc,
        "blockers": list(report.blockers),
        "evidence": report.evidence,
    }
    _write_readiness_artifact(settings.gbsv_nfl_data_dir, "readiness_report", payload)
    typer.echo(json.dumps(payload, indent=2))
    if fail_on_blockers and not report.ready:
        raise typer.Exit(1)


def _latest_readiness_artifact() -> Path:
    artifacts = sorted(Path("docs/audits/readiness").glob("*/readiness_report_*.json"))
    if not artifacts:
        raise typer.BadParameter("no readiness_report artifacts found")
    return artifacts[-1]


def _load_readiness_artifact(path: Path, max_age_hours: int) -> dict[str, object]:
    if not path.exists():
        raise typer.BadParameter(f"readiness artifact does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"readiness artifact is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise typer.BadParameter("readiness artifact must contain a JSON object")

    blockers = payload.get("blockers")
    ready = payload.get("ready")
    generated_at = payload.get("generated_at_utc")
    if not isinstance(ready, bool):
        raise typer.BadParameter("readiness artifact ready field must be boolean")
    if not isinstance(blockers, list):
        raise typer.BadParameter("readiness artifact blockers field must be a list")
    if not isinstance(generated_at, str):
        raise typer.BadParameter("readiness artifact generated_at_utc field must be a string")

    generated_dt = _parse_utc(generated_at)
    age_hours = (datetime.now(UTC) - generated_dt).total_seconds() / 3600
    if age_hours > max_age_hours:
        payload = {**payload, "ready": False}
        payload["blockers"] = [
            *[str(blocker) for blocker in blockers],
            f"readiness artifact is stale: {age_hours:.2f}h > {max_age_hours}h",
        ]
    return payload


app.add_typer(models_app, name="models")


@pipeline.command("live-dry-run")
def live_dry_run(
    season: Annotated[int, typer.Option(min=1920, help="Season to dry-run")],
    capture_limit: Annotated[
        int,
        typer.Option(
            min=0,
            help="Maximum paid current-odds captures; 0 runs from stored observations only.",
        ),
    ] = 1,
) -> None:
    """Write local live-board JSON, CSV, and HTML artifacts."""
    from gbsv_nfl.pipeline.live import result_dict, run_live_dry_run

    settings = get_settings()
    result = run_live_dry_run(settings, season, capture_limit=capture_limit)
    typer.echo(json.dumps(result_dict(result), indent=2, allow_nan=False))


@pipeline.command("board")
def prediction_board(
    season: Annotated[int, typer.Option(min=1920, help="Season for the prediction board")],
    capture_limit: Annotated[
        int,
        typer.Option(
            min=0,
            help="Maximum paid current-odds captures; 0 runs from stored observations only.",
        ),
    ] = 0,
) -> None:
    """Build the versioned 15-cell prediction board. Official staking remains PASS."""
    from gbsv_nfl.pipeline.board import run_prediction_board

    settings = get_settings()
    result = run_prediction_board(settings, season, capture_limit=capture_limit)
    typer.echo(json.dumps(asdict(result), indent=2, allow_nan=False))


@pipeline.command("weekly-dry-run")
def weekly_dry_run(season: Annotated[int, typer.Option(help="Season to dry-run")]) -> None:
    """Run the local weekly pipeline for dry-run testing."""
    import json
    from contextlib import suppress
    from datetime import UTC, datetime, timedelta

    from gbsv_nfl.canonical.venues import resolve_venue
    from gbsv_nfl.domain.models import GameStatus
    from gbsv_nfl.ingestion.odds_snapshot import capture_upcoming_odds_snapshots
    from gbsv_nfl.models.baseline import (
        build_dataset,
        promote_model_quality,
        walk_forward_train_predict,
    )
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.providers.the_odds_api import TheOddsApi
    from gbsv_nfl.providers.virtual_crossing import VirtualCrossing
    from gbsv_nfl.settings import get_settings
    from gbsv_nfl.storage.observations import ObservationStore
    from gbsv_nfl.storage.raw import RawObjectStore

    settings = get_settings()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    obs_store = ObservationStore(settings.gbsv_nfl_data_dir)

    # 1) nflverse schedule
    schedule = NflverseSchedules(raw_store).fetch(season)

    # 2) odds snapshot
    if settings.the_odds_api_key and settings.the_odds_api_key.get_secret_value():
        adapter_odds = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
        with suppress(Exception):
            capture_upcoming_odds_snapshots(
                adapter_odds,
                schedule.records,
                obs_store,
                detail_event_limit=5,
            )

    # 3) weather: max 3 resolved venues; skip unresolved; persist raw; on API error continue
    if settings.virtual_crossing_api_key and settings.virtual_crossing_api_key.get_secret_value():
        adapter_vc = VirtualCrossing(
            settings.virtual_crossing_api_key.get_secret_value(), raw_store
        )
        weather_count = 0
        for record in schedule.records:
            if record.game.status != GameStatus.SCHEDULED:
                continue
            v = record.venue_observation.venue_id
            venue = resolve_venue(v)
            if not venue.latitude or not venue.longitude:
                continue

            start = record.game.scheduled_start_utc - timedelta(hours=1)
            end = record.game.scheduled_start_utc + timedelta(hours=4)
            with suppress(Exception):
                adapter_vc.fetch_hourly(venue.latitude, venue.longitude, start, end)

            weather_count += 1
            if weather_count >= 3:
                break

    # 4) features for SCHEDULED games
    # 5) score stub if 2025 artifact exists, else features only
    df = build_dataset(settings.gbsv_nfl_data_dir, season)

    preds = walk_forward_train_predict(df, "home_win")
    model_quality, quality_blockers = promote_model_quality(preds)
    for p in preds:
        p["model_quality"] = model_quality
        p["model_quality_blockers"] = list(quality_blockers)
        if "clv" not in p:
            p["clv"] = None

    # 6) write data/pipeline/YYYY-MM-DD/ (gitignored)
    today_str = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = settings.gbsv_nfl_data_dir / "pipeline" / today_str
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "predictions.json", "w") as f:
        json.dump(preds, f, indent=2)

    # Also write features
    df.to_json(out_dir / "features.json", orient="records", indent=2)

    (out_dir / "model_quality.json").write_text(
        json.dumps(
            {
                "model_quality": model_quality,
                "quality_blockers": list(quality_blockers),
                "prediction_count": len(preds),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    typer.echo(f"Pipeline dry-run complete for season {season}")


def _write_readiness_artifact(data_dir: Path, stem: str, payload: dict[str, object]) -> None:
    audits_root = Path("docs") / "audits" / "readiness" / datetime.now(UTC).date().isoformat()
    audits_root.mkdir(parents=True, exist_ok=True)
    artifact = audits_root / f"{stem}_{datetime.now(UTC).strftime('%H%M%S')}.json"
    artifact.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _match_events_to_schedule(
    events_payload: list[object],
    schedule_records: tuple[NflverseScheduleRecord, ...],
) -> list[tuple[dict[str, object], NflverseScheduleRecord]]:
    matched: list[tuple[dict[str, object], NflverseScheduleRecord]] = []
    for event in events_payload:
        if not isinstance(event, dict):
            continue
        try:
            home = _required_string(event, "home_team")
            away = _required_string(event, "away_team")
            kickoff = _parse_utc(_required_string(event, "commence_time"))
            home_team_id = resolve_team(home).team_id
            away_team_id = resolve_team(away).team_id
        except ValueError:
            continue
        for record in schedule_records:
            game = record.game
            home_ok = game.home_team_id == home_team_id
            away_ok = game.away_team_id == away_team_id
            kickoff_ok = abs(game.scheduled_start_utc - kickoff) <= timedelta(minutes=10)
            if home_ok and away_ok and kickoff_ok:
                matched.append((event, record))
                break
    return matched


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return parsed.astimezone(UTC)


def _required_string(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing required string field: {key}")
    return value
