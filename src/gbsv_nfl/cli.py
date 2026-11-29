"""Discoverable command-line entry point."""

import json
from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Annotated

import httpx
import typer

from gbsv_nfl.canonical.clock import parse_utc
from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.cli_historical import app as historical_app
from gbsv_nfl.cli_models import models_app
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME
from gbsv_nfl.evaluation.clv_report import GameMeta
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date
from gbsv_nfl.evaluation.picks import (
    DEFAULT_LOOKAHEAD_HOURS,
    build_today_pick_card,
    write_today_pick_card,
)
from gbsv_nfl.evaluation.readiness_strict import (
    ReadinessThresholds,
    evaluate_readiness,
    parse_required_targets_csv,
)
from gbsv_nfl.ingestion.odds_snapshot import capture_upcoming_odds_snapshots
from gbsv_nfl.logging_redact import safe_error_text
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TheOddsApi, validate_regions
from gbsv_nfl.settings import Settings, get_settings
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.tracking.ledger import BetRecord

app = typer.Typer(no_args_is_help=True)
providers = typer.Typer(no_args_is_help=True)
ingest = typer.Typer(no_args_is_help=True)
pipeline = typer.Typer(no_args_is_help=True)
reports = typer.Typer(no_args_is_help=True)
app.add_typer(providers, name="providers")
app.add_typer(ingest, name="ingest")
app.add_typer(pipeline, name="pipeline")
app.add_typer(reports, name="reports")
app.add_typer(historical_app, name="historical")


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
                    venue.venue_id,
                    resp.data,
                    resp.raw_payload_ref or "",
                    ingested_at_utc=datetime.now(UTC),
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
    """Capture directly quoted Odds API snapshots for upcoming matched events."""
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
        create_observation_store(settings.gbsv_nfl_data_dir, settings=settings),
        region=settings.the_odds_api_regions,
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
                "dropped_quote_count": result.dropped_quote_count,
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
    regions: Annotated[
        str,
        typer.Option(help="Odds API regions; empty uses THE_ODDS_API_REGIONS setting"),
    ] = "",
) -> None:
    """Backfill historical event odds in a bounded UTC date window."""
    settings = get_settings()
    if not settings.the_odds_api_key or not settings.the_odds_api_key.get_secret_value():
        typer.echo("UNAVAILABLE: THE_ODDS_API_KEY is not configured", err=True)
        raise typer.Exit(2)
    try:
        region = validate_regions(regions or settings.the_odds_api_regions)
    except ValueError as error:
        raise typer.BadParameter(safe_error_text(error)) from error

    try:
        start_day = date.fromisoformat(start_date)
        end_day = date.fromisoformat(end_date)
    except ValueError as error:
        raise typer.BadParameter("start-date and end-date must use YYYY-MM-DD") from error
    if end_day < start_day:
        raise typer.BadParameter("end-date must be on or after start-date")

    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    observation_store = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings)
    schedule = NflverseSchedules(raw_store).fetch(season)
    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)

    total_observed = 0
    total_inserted = 0
    total_duplicates = 0
    total_dropped = 0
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
        day_dropped = 0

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
                    region=region,
                )
            except httpx.HTTPStatusError:
                continue

            if not isinstance(odds_response.data, dict) or odds_response.raw_payload_ref is None:
                continue

            from gbsv_nfl.providers.normalization import normalize_event_odds

            normalized = normalize_event_odds(
                odds_response.data,
                game_id=record.game.game_id,
                raw_payload_ref=odds_response.raw_payload_ref,
                ingested_at_utc=datetime.now(UTC),
            )
            if not normalized.observations:
                continue
            silver = observation_store.persist_normalized(
                normalized.observations, normalized.dropped
            )
            day_observed += len(normalized.observations)
            day_inserted += silver.observations.inserted_count
            day_duplicates += silver.observations.duplicate_count
            day_dropped += len(normalized.dropped)

        processed_days.append(
            {
                "date": day.isoformat(),
                "matched_events": len(matched),
                "observed_count": day_observed,
                "inserted_count": day_inserted,
                "duplicate_count": day_duplicates,
                "dropped_quote_count": day_dropped,
            }
        )
        total_observed += day_observed
        total_inserted += day_inserted
        total_duplicates += day_duplicates
        total_dropped += day_dropped
        day += timedelta(days=1)

    result = {
        "season": season,
        "regions": region,
        "window_start": start_day.isoformat(),
        "window_end": end_day.isoformat(),
        "processed_days": processed_days,
        "blocked_days": blocked_days,
        "totals": {
            "observed_count": total_observed,
            "inserted_count": total_inserted,
            "duplicate_count": total_duplicates,
            "dropped_quote_count": total_dropped,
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
    store = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings)
    observations = store.for_provider_timestamp_date(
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


_POPULATION_HELP = (
    "Ledger records to include: picks (BET + LEAN, default), bets (BET only), quoted "
    "(every quoted cell, incl. PASS) or all (incl. unquoted cells)"
)


def _ledger_records_or_exit(
    settings: Settings, season: int | None
) -> tuple[tuple[BetRecord, ...], str]:
    from gbsv_nfl.evaluation.live_clv import read_ledger_records

    try:
        return read_ledger_records(settings.gbsv_nfl_data_dir, season=season)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error


def _check_population(population: str) -> str:
    from gbsv_nfl.evaluation.live_clv import POPULATIONS

    if population not in POPULATIONS:
        raise typer.BadParameter(f"--population must be one of {sorted(POPULATIONS)}")
    return population


@reports.command("clv")
def clv_report(
    season: Annotated[
        int | None, typer.Option(min=1920, help="Limit ledger records to one season")
    ] = None,
    population: Annotated[str, typer.Option(help=_POPULATION_HELP)] = "picks",
    pipeline_dir: Annotated[
        str | None,
        typer.Option(
            "--pipeline-dir",
            help="LEGACY: Stack B pipeline run directory with predictions.json and "
            "features.json. When given, the report is built from that run instead of "
            "the bet ledger.",
        ),
    ] = None,
) -> None:
    """Emit a read-only CLV report from the bet ledger (default) or a legacy pipeline run.

    Diagnostic only: this report is not wired into any model promotion gate. The default
    reads the board-published bet ledger and applies the ledger's own CLV summary
    (``compute_clv_summary``, method ``same_book_two_sided_v2``) overall and per segment x
    market. ``--pipeline-dir`` keeps the legacy Stack B strict same-book report.
    """
    settings = get_settings()
    if pipeline_dir is not None:
        run_dir = Path(pipeline_dir)
        for name in ("predictions.json", "features.json"):
            if not (run_dir / name).exists():
                raise typer.BadParameter(f"missing {run_dir / name}")
        payload = {"source": "pipeline_legacy", **_build_clv_report_payload(settings, run_dir)}
        typer.echo(json.dumps(payload, indent=2))
        return

    from gbsv_nfl.evaluation.live_clv import ledger_clv_summary

    records, source = _ledger_records_or_exit(settings, season)
    summary = ledger_clv_summary(
        records,
        population=_check_population(population),
        season=season,
        ledger_source=source,
    )
    typer.echo(json.dumps(summary, indent=2, allow_nan=False))


@reports.command("live-clv")
def live_clv_report(
    season: Annotated[
        int | None, typer.Option(min=1920, help="Limit ledger records to one season")
    ] = None,
    population: Annotated[str, typer.Option(help=_POPULATION_HELP)] = "picks",
    as_of: Annotated[
        str | None,
        typer.Option(
            "--as-of",
            help="Timezone-aware ISO instant; games kicking off later are pending "
            "(defaults to now, UTC)",
        ),
    ] = None,
    bootstrap_samples: Annotated[
        int, typer.Option(min=0, help="Bootstrap resamples for the CI of the mean (0 = off)")
    ] = 2000,
    seed: Annotated[int, typer.Option(help="Bootstrap seed (reproducible CIs)")] = 20261129,
    output: Annotated[
        str | None, typer.Option("--output", help="Also write the JSON report to this path")
    ] = None,
    markdown: Annotated[
        str | None, typer.Option("--markdown", help="Also write a markdown summary to this path")
    ] = None,
) -> None:
    """Live CLV of board-published picks from the bet ledger. Read-only; not a gate.

    Per segment x market, per week and overall: n, mean/median signed CLV in no-vig
    probability (and percentage points) and in line points, share positive, a seeded
    bootstrap CI, and coverage (pending, and why records lack a comparable close).
    """
    from gbsv_nfl.evaluation.live_clv import build_live_clv_report, render_markdown

    if as_of is None:
        as_of_utc = datetime.now(UTC)
    else:
        try:
            as_of_utc = _parse_utc(as_of)
        except ValueError as error:
            raise typer.BadParameter(f"--as-of: {error}") from error
    settings = get_settings()
    records, source = _ledger_records_or_exit(settings, season)
    report = build_live_clv_report(
        records,
        as_of_utc=as_of_utc,
        population=_check_population(population),
        season=season,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        ledger_source=source,
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    if markdown is not None:
        md = Path(markdown)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_markdown(report), encoding="utf-8")
    typer.echo(text)


@reports.command("grade-picks")
def grade_picks_report(
    picks_dir: Annotated[
        str | None,
        typer.Option(
            "--picks-dir",
            help="Directory of <date>/today_card_*.json; defaults to data/picks/",
        ),
    ] = None,
    features: Annotated[
        str | None,
        typer.Option(
            "--features",
            help=(
                "LEGACY: a Stack B features.json carrying realized scores. Without it, "
                "scores come from the nflverse schedule (FG) and play-by-play (1H/1Q)."
            ),
        ),
    ] = None,
    season: Annotated[
        list[int] | None,
        typer.Option(
            "--season",
            min=1920,
            help="Season(s) to fetch outcomes for; defaults to the leans' kickoff seasons",
        ),
    ] = None,
    output: Annotated[
        str | None,
        typer.Option("--output", help="Optional path to write per-pick grades JSON"),
    ] = None,
) -> None:
    """Settle every emitted lean against realized scores. Read-only; not a promotion gate.

    Missing scores stay missing: the lean is reported ungraded with its reason.
    """
    from dataclasses import asdict

    from gbsv_nfl.evaluation.pick_grading import (
        grade_loaded_leans,
        load_leans,
        outcomes_from_feature_rows,
    )
    from gbsv_nfl.evaluation.realized_outcomes import (
        load_realized_outcomes,
        nflverse_fetchers,
        outcome_join_diagnostics,
        seasons_for_leans,
    )

    settings = get_settings()
    picks_path = Path(picks_dir) if picks_dir else settings.gbsv_nfl_data_dir / "picks"
    if not picks_path.is_dir():
        raise typer.BadParameter(f"missing picks directory {picks_path}")
    cards, raw_leans = load_leans(picks_path)

    outcome_source: dict[str, object]
    if features is not None:
        features_path = Path(features)
        if not features_path.exists():
            raise typer.BadParameter(f"missing {features_path}")
        rows = json.loads(features_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise typer.BadParameter(f"{features_path} must contain a list of feature rows")
        outcomes = outcomes_from_feature_rows(rows)
        outcome_source = {"source": "stack_b_features_legacy", "path": str(features_path)}
        join: dict[str, object] | None = None
    else:
        seasons = tuple(season) if season else seasons_for_leans(raw_leans)
        fetch_schedule, fetch_period_boxes = nflverse_fetchers(settings.gbsv_nfl_data_dir)
        realized = load_realized_outcomes(
            seasons, fetch_schedule=fetch_schedule, fetch_period_boxes=fetch_period_boxes
        )
        outcomes = realized.outcomes
        outcome_source = realized.summary()
        join = outcome_join_diagnostics(raw_leans, realized)

    summary, grades = grade_loaded_leans(cards, raw_leans, outcomes)
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([g.model_dump(mode="json") for g in grades], indent=2), encoding="utf-8"
        )
    payload = {
        "picks_dir": str(picks_path),
        "features_path": str(features) if features is not None else None,
        "outcome_source": outcome_source,
        "outcome_join": join,
        **asdict(summary),
    }
    typer.echo(json.dumps(payload, indent=2, allow_nan=False))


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
    store = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings)
    observations = store.for_provider_timestamp_date(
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
    unlock_staking: Annotated[
        bool | None,
        typer.Option(
            "--unlock-staking/--no-unlock-staking",
            help=(
                "Override PASS policy for qualifying edges. "
                "Default follows GBSV_NFL_UNLOCK_STAKING."
            ),
        ),
    ] = None,
) -> None:
    settings = get_settings()
    resolved_unlock_staking = (
        settings.gbsv_nfl_unlock_staking if unlock_staking is None else unlock_staking
    )
    result = (
        write_today_pick_card(
            settings.gbsv_nfl_data_dir,
            season=season,
            lookahead_hours=lookahead_hours,
            unlock_staking=resolved_unlock_staking,
        )
        if write_artifact
        else build_today_pick_card(
            settings.gbsv_nfl_data_dir,
            season=season,
            lookahead_hours=lookahead_hours,
            unlock_staking=resolved_unlock_staking,
        )
    )
    payload = dict(result.payload)
    if result.artifact_path is not None:
        payload["artifact_path"] = str(result.artifact_path)
    typer.echo(json.dumps(payload, indent=2, allow_nan=False))


@reports.command("readiness")
def readiness_report(
    min_games_covered_today: Annotated[
        int | None,
        typer.Option(
            min=1,
            help=(
                "Minimum games with same-day observations. "
                "Default follows hosted picks threshold."
            ),
        ),
    ] = None,
    min_full_15_groups_today: Annotated[
        int | None,
        typer.Option(min=0, help="Minimum event-book groups with all 15 quoted cells."),
    ] = None,
    max_observation_age_hours: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Maximum allowed age for latest observation. Default follows hosted picks.",
        ),
    ] = None,
    min_rows_per_required_target: Annotated[
        int | None,
        typer.Option(
            min=1,
            help=(
                "Minimum prediction rows required per required target label. "
                "Default follows hosted picks threshold."
            ),
        ),
    ] = None,
    min_distinct_games_per_required_target: Annotated[
        int | None,
        typer.Option(
            min=1,
            help=(
                "Minimum distinct games required per required target label. "
                "Default follows hosted picks threshold."
            ),
        ),
    ] = None,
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
    resolved_min_games_covered = (
        settings.hosted_picks_min_games_covered
        if min_games_covered_today is None
        else min_games_covered_today
    )
    resolved_min_full_15_groups = (
        settings.hosted_picks_min_full_15_groups
        if min_full_15_groups_today is None
        else min_full_15_groups_today
    )
    resolved_max_observation_age_hours = (
        settings.hosted_picks_max_observation_age_hours
        if max_observation_age_hours is None
        else max_observation_age_hours
    )
    resolved_min_rows_per_required_target = (
        settings.hosted_picks_min_rows_per_required_target
        if min_rows_per_required_target is None
        else min_rows_per_required_target
    )
    resolved_min_distinct_games_per_required_target = (
        settings.hosted_picks_min_distinct_games_per_required_target
        if min_distinct_games_per_required_target is None
        else min_distinct_games_per_required_target
    )
    report = evaluate_readiness(
        settings.gbsv_nfl_data_dir,
        thresholds=ReadinessThresholds(
            min_games_covered_today=resolved_min_games_covered,
            min_full_15_groups_today=resolved_min_full_15_groups,
            max_observation_age_hours=resolved_max_observation_age_hours,
            min_rows_per_required_target=resolved_min_rows_per_required_target,
            min_distinct_games_per_required_target=(
                resolved_min_distinct_games_per_required_target
            ),
            required_fg_targets=parse_required_targets_csv(
                settings.hosted_picks_required_fg_targets,
                default=("home_win",),
            ),
            required_1h_targets=parse_required_targets_csv(
                settings.hosted_picks_required_1h_targets,
                default=("home_win_1h",),
            ),
            required_1q_targets=parse_required_targets_csv(
                settings.hosted_picks_required_1q_targets,
                default=("home_win_1q",),
            ),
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
    unlock_staking: Annotated[
        bool | None,
        typer.Option(
            "--unlock-staking/--no-unlock-staking",
            help=(
                "Override PASS policy in board payload. "
                "Default follows GBSV_NFL_UNLOCK_STAKING."
            ),
        ),
    ] = None,
) -> None:
    """Build the versioned 15-cell prediction board. Official staking remains PASS."""
    from gbsv_nfl.pipeline.board import run_prediction_board

    settings = get_settings()
    resolved_unlock_staking = (
        settings.gbsv_nfl_unlock_staking if unlock_staking is None else unlock_staking
    )
    result = run_prediction_board(
        settings,
        season,
        capture_limit=capture_limit,
        unlock_staking=resolved_unlock_staking,
    )
    typer.echo(json.dumps(asdict(result), indent=2, allow_nan=False))


@pipeline.command("publish")
def pipeline_publish(
    all_pipeline_dirs: Annotated[
        bool,
        typer.Option(
            "--all-pipeline-dirs",
            help=(
                "Publish every pipeline/<date>/ artifact set instead of only the newest "
                "(default). Use only for backfills; the host hydrates all of them."
            ),
        ),
    ] = False,
) -> None:
    """Publish genuine latest-retrain artifacts to the hydration blob.

    Reproducible, auditable replacement for one-off ``az storage blob upload``.
    Run after ``weekly-dry-run`` so the host hydrates real, fresh artifacts.
    """
    from gbsv_nfl.storage.blob_sync import (
        publish_artifacts,
        publish_persistence_configured,
        publishable_blob_names,
    )

    settings = get_settings()
    data_dir = settings.gbsv_nfl_data_dir
    if not publish_persistence_configured():
        typer.echo(
            "blob persistence not configured (set GBSV_NFL_BLOB_ACCOUNT or "
            "AzureWebJobsStorage__accountName, and GBSV_NFL_BLOB_CONTAINER); nothing published"
        )
        raise typer.Exit(code=1)

    names = publishable_blob_names(data_dir, only_latest_pipeline=not all_pipeline_dirs)
    if not names:
        typer.echo(f"no publishable artifacts found under {data_dir}")
        raise typer.Exit(code=1)

    count = publish_artifacts(data_dir, only_latest_pipeline=not all_pipeline_dirs)
    typer.echo(json.dumps({"published_count": count, "blobs": names}, indent=2))


@pipeline.command("weekly-dry-run")
def weekly_dry_run(
    season: Annotated[int, typer.Option(help="Season to dry-run")],
    continue_on_ingestion_error: Annotated[
        bool,
        typer.Option(
            "--continue-on-ingestion-error",
            help=(
                "Record provider ingestion errors in pipeline_run.json and continue with "
                "already-stored data instead of aborting. Errors are always echoed."
            ),
        ),
    ] = False,
    weather_venue_limit: Annotated[
        int,
        typer.Option(
            "--weather-venue-limit",
            help=(
                "Maximum number of scheduled games to fetch pre-kickoff weather for per run "
                "(provider budget). Games beyond the limit are recorded as skips."
            ),
        ),
    ] = 3,
    train_min_season: Annotated[
        int | None,
        typer.Option(
            "--train-min-season",
            help=(
                "Earliest season included in the walk-forward training dataset. Defaults to "
                "the model package constant DEFAULT_TRAIN_MIN_SEASON."
            ),
        ),
    ] = None,
) -> None:
    """Run the local weekly pipeline for dry-run testing.

    Provider ingestion failures abort the run by default. With
    ``--continue-on-ingestion-error`` they are recorded explicitly in the run manifest
    and echoed; they are never silently swallowed.
    """
    import json
    from dataclasses import asdict
    from datetime import UTC, datetime, timedelta

    from gbsv_nfl.canonical.venues import resolve_venue
    from gbsv_nfl.domain.models import GameStatus
    from gbsv_nfl.ingestion.odds_snapshot import capture_upcoming_odds_snapshots
    from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS, predict_target_with_variant
    from gbsv_nfl.models.baseline import (
        DEFAULT_TRAIN_MIN_SEASON,
        REGRESSION_TARGETS,
        FoldSkip,
        build_dataset,
    )
    from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
    from gbsv_nfl.models.quality import (
        classification_quality_metrics,
        promote_classification_quality,
        regression_quality_metrics,
        strict_regression_promotion,
    )
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.providers.the_odds_api import TheOddsApi
    from gbsv_nfl.providers.virtual_crossing import VirtualCrossing, normalize_weather_response
    from gbsv_nfl.settings import get_settings
    from gbsv_nfl.storage.raw import RawObjectStore
    from gbsv_nfl.storage.weather import WeatherStore

    if weather_venue_limit < 0:
        raise typer.BadParameter("--weather-venue-limit must be >= 0")
    effective_train_min_season = (
        DEFAULT_TRAIN_MIN_SEASON if train_min_season is None else train_min_season
    )
    if effective_train_min_season > season:
        raise typer.BadParameter("--train-min-season must be <= --season")
    settings = get_settings()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    obs_store = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings)
    weather_store = WeatherStore(settings.gbsv_nfl_data_dir)
    run_started_utc = datetime.now(UTC)
    ingestion_errors: list[dict[str, str]] = []
    ingestion_skips: list[dict[str, str]] = []

    def _ingestion_failure(stage: str, error: Exception) -> None:
        safe_message = safe_error_text(error)
        entry = {"stage": stage, "error_type": type(error).__name__, "error": safe_message}
        typer.echo(f"INGESTION ERROR [{stage}] {type(error).__name__}: {safe_message}", err=True)
        if not continue_on_ingestion_error:
            raise typer.Exit(code=2) from error
        ingestion_errors.append(entry)

    # 1) nflverse schedule (required; the run cannot continue without it)
    schedule = NflverseSchedules(raw_store).fetch(season)

    # 2) odds snapshot
    if settings.the_odds_api_key and settings.the_odds_api_key.get_secret_value():
        adapter_odds = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
        try:
            capture_upcoming_odds_snapshots(
                adapter_odds,
                schedule.records,
                obs_store,
                region=settings.the_odds_api_regions,
                detail_event_limit=5,
            )
        except Exception as error:
            _ingestion_failure("the_odds_api.capture_upcoming_odds_snapshots", error)
    else:
        ingestion_skips.append(
            {"stage": "the_odds_api", "reason": "THE_ODDS_API_KEY not configured"}
        )

    # 3) weather: normalized into the silver weather store so features can use it.
    #    Unresolved venues and games beyond the venue limit are recorded, never skipped silently.
    weather_rows_persisted = 0
    if settings.virtual_crossing_api_key and settings.virtual_crossing_api_key.get_secret_value():
        adapter_vc = VirtualCrossing(
            settings.virtual_crossing_api_key.get_secret_value(), raw_store
        )
        weather_count = 0
        for record in schedule.records:
            if record.game.status != GameStatus.SCHEDULED:
                continue
            if record.game.scheduled_start_utc <= run_started_utc:
                # Only pre-kickoff windows are fetched; anything else would not be a
                # pre-event signal for this game.
                continue
            if weather_count >= weather_venue_limit:
                ingestion_skips.append(
                    {
                        "stage": "virtual_crossing",
                        "reason": (
                            f"weather venue limit {weather_venue_limit} reached; game "
                            f"{record.game.game_id} not fetched"
                        ),
                    }
                )
                continue
            # The registry is keyed by the nflverse stadium_id (source key), not by the
            # canonical UUID; keying by UUID made every venue look unresolved.
            source_venue_id = record.venue_observation.source_venue_id
            source_venue_name = record.venue_observation.source_venue_name
            venue = resolve_venue(source_venue_id)
            if venue.is_unresolved or venue.latitude is None or venue.longitude is None:
                ingestion_skips.append(
                    {
                        "stage": "virtual_crossing",
                        "reason": (
                            f"venue {source_venue_id} ({source_venue_name}) "
                            f"has no coordinates for game {record.game.game_id}"
                        ),
                    }
                )
                continue

            start = record.game.scheduled_start_utc - timedelta(hours=1)
            end = record.game.scheduled_start_utc + timedelta(hours=4)
            try:
                response = adapter_vc.fetch_hourly(venue.latitude, venue.longitude, start, end)
            except Exception as error:
                _ingestion_failure(f"virtual_crossing.fetch_hourly[{record.game.game_id}]", error)
                continue

            weather_count += 1
            ingested_at = datetime.now(UTC)
            weather_rows = normalize_weather_response(
                venue.venue_id,
                response.data,
                response.raw_payload_ref or "",
                ingested_at_utc=ingested_at,
            )
            if not weather_rows:
                ingestion_skips.append(
                    {
                        "stage": "virtual_crossing",
                        "reason": (
                            f"provider returned no hourly rows for game {record.game.game_id} "
                            f"venue {source_venue_id}"
                        ),
                    }
                )
                continue
            write = weather_store.persist(weather_rows, ingested_at_utc=ingested_at)
            weather_rows_persisted += write.inserted_count
    else:
        ingestion_skips.append(
            {"stage": "virtual_crossing", "reason": "VIRTUAL_CROSSING_API_KEY not configured"}
        )

    # 4) features for SCHEDULED games
    # 5) walk-forward predictions per target
    df = build_dataset(
        settings.gbsv_nfl_data_dir, season, min_season=effective_train_min_season
    )
    source_gaps = list(df.attrs.get("source_gaps", []))
    for gap in source_gaps:
        typer.echo(
            f"SOURCE GAP season={gap['season']} source={gap['source']}: {gap['error']}",
            err=True,
        )
    if df.empty:
        typer.echo("Dataset is empty; refusing to write empty pipeline artifacts.", err=True)
        raise typer.Exit(code=2)

    target_columns = (
        "home_win",
        "home_cover",
        "over",
        "home_win_1h",
        "home_cover_1h",
        "over_1h",
        "home_win_1q",
        "home_cover_1q",
        "over_1q",
        "away_team_total_1q",
        "home_team_total_1q",
        "away_team_total_1h",
        "home_team_total_1h",
        "away_team_total",
        "home_team_total",
    )
    preds: list[dict[str, object]] = []
    quality_by_target: dict[str, dict[str, object]] = {}
    fold_skips_by_target: dict[str, list[dict[str, str]]] = {}
    for target_column in target_columns:
        fold_skips: list[FoldSkip] = []
        target_preds = predict_target_with_variant(df, target_column, fold_skips=fold_skips)
        if target_column in REGRESSION_TARGETS:
            model_quality, quality_blockers = strict_regression_promotion(target_preds)
            quality_metrics = regression_quality_metrics(target_preds)
            model_kind = "regression"
        else:
            model_quality, quality_blockers = promote_classification_quality(
                target_preds,
                require_market_baseline=target_column.startswith("home_win"),
            )
            quality_metrics = classification_quality_metrics(target_preds)
            model_kind = "classification"
        fold_skips_by_target[target_column] = [asdict(skip) for skip in fold_skips]
        quality_by_target[target_column] = {
            "model_kind": model_kind,
            "model_variant": PRODUCTION_VARIANTS.get(target_column),
            "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
            "model_quality": model_quality,
            "quality_blockers": list(quality_blockers),
            "metrics": quality_metrics,
            "prediction_count": len(target_preds),
            "fold_skip_count": len(fold_skips),
        }
        if quality_blockers:
            typer.echo(
                f"TARGET {target_column} failed promotion with blockers: {quality_blockers}",
                err=True,
            )
        for p in target_preds:
            if p.get("model_input_policy_version") != MODEL_INPUT_POLICY_VERSION:
                raise RuntimeError(
                    "prediction model-input policy does not match the active policy: "
                    f"target={target_column}"
                )
            p["model_quality"] = model_quality
            p["model_quality_blockers"] = list(quality_blockers)
            p["model_variant"] = PRODUCTION_VARIANTS.get(target_column)
            if "clv" not in p:
                raise RuntimeError(
                    f"prediction for target={target_column} is missing the clv field"
                )
        preds.extend(target_preds)

    # 6) write data/pipeline/YYYY-MM-DD/ (gitignored)
    today_str = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = settings.gbsv_nfl_data_dir / "pipeline" / today_str
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "predictions.json", "w") as f:
        json.dump(preds, f, indent=2, allow_nan=False)

    # Also write features. Keep this run's exact rows in memory too: CLV enrichment
    # must use the decision times of THIS run's features, never a features.json that a
    # concurrent same-day run may have overwritten in the shared date directory.
    df.to_json(out_dir / "features.json", orient="records", indent=2)
    run_features = json.loads(df.to_json(orient="records"))

    # Join captured same-book two-sided prints to populate real per-prediction CLV,
    # replacing the modelling-stage ``clv=None`` placeholders where the silver store
    # has comparable prints. This enrichment itself is informational; the separately
    # documented Option B gate is applied below after quality metrics are recomputed.
    _enrich_predictions_with_clv(settings, out_dir, preds, features=run_features)
    with open(out_dir / "predictions.json", "w") as f:
        json.dump(preds, f, indent=2, allow_nan=False)

    # Recompute real CLV metrics from the joined values so model_quality.json agrees
    # with predictions.json. The subsequent _apply_clv_gate call is the isolated,
    # pre-registered Option B promotion path; this aggregation does not decide it.
    _apply_real_clv_metrics(preds, quality_by_target)

    # ADR_CLV_BENCHMARK_METHODOLOGY Option B (accepted 2026-10-04): additive forward-CLV
    # OR-path. Closing-line verdicts are never weakened; a stub may be upgraded only when
    # the pre-registered N / BCa-lower-95 / beat-rate conditions all hold.
    _apply_clv_gate(preds, quality_by_target)
    with open(out_dir / "predictions.json", "w") as f:
        json.dump(preds, f, indent=2, allow_nan=False)
    fg_quality = quality_by_target["home_win"]
    model_quality = str(fg_quality["model_quality"])
    fg_blockers = fg_quality["quality_blockers"]
    quality_blockers = tuple(str(b) for b in fg_blockers) if isinstance(fg_blockers, list) else ()

    # Read-only forward CLV diagnostic over captured same-book two-sided prints.
    # Not a promotion gate; records whether the model's picked sides beat the close.
    _write_clv_report(settings, out_dir)

    (out_dir / "model_quality.json").write_text(
        json.dumps(
            {
                "model_quality": model_quality,
                "quality_blockers": list(quality_blockers),
                "prediction_count": len(preds),
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "target_quality": quality_by_target,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    (out_dir / "pipeline_run.json").write_text(
        json.dumps(
            {
                "season": season,
                "run_started_utc": run_started_utc.isoformat(),
                "run_completed_utc": datetime.now(UTC).isoformat(),
                "continue_on_ingestion_error": continue_on_ingestion_error,
                "ingestion_errors": ingestion_errors,
                "ingestion_skips": ingestion_skips,
                "weather_venue_limit": weather_venue_limit,
                "weather_rows_persisted": weather_rows_persisted,
                "source_gaps": source_gaps,
                "fold_skips_by_target": fold_skips_by_target,
                "train_min_season": effective_train_min_season,
                "dataset_seasons": sorted(int(value) for value in df["season"].unique()),
                "dataset_row_count": len(df),
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "production_variants": PRODUCTION_VARIANTS,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    typer.echo(
        f"Pipeline dry-run complete for season {season} "
        f"(ingestion_errors={len(ingestion_errors)}, source_gaps={len(source_gaps)})"
    )


def _game_meta_from_feature_rows(
    features: list[dict[str, object]],
) -> dict[str, GameMeta]:
    """Build the game_id -> GameMeta map used by the CLV join and report."""
    game_meta: dict[str, GameMeta] = {}
    for feature_row in features:
        game_id = feature_row.get("game_id")
        home_team_id = feature_row.get("home_team_id")
        away_team_id = feature_row.get("away_team_id")
        kickoff_raw = feature_row.get("kickoff_utc")
        if not (game_id and home_team_id and away_team_id and kickoff_raw):
            continue
        kickoff = parse_utc(str(kickoff_raw))
        entry_raw = feature_row.get("feature_as_of_utc")
        entry = parse_utc(str(entry_raw)) if entry_raw else None
        game_meta[str(game_id)] = GameMeta(
            home_team_id=str(home_team_id),
            away_team_id=str(away_team_id),
            kickoff_utc=kickoff,
            # CLV entry price = the price available when this game's pick was decided.
            # Walk-forward rows are featurized at kickoff (feature_as_of = min(kickoff,
            # dataset as-of)); such a pick has no pre-close decision price, so it keeps
            # the legacy earliest-snapshot measure, labelled entry_anchor=earliest_snapshot.
            entry_as_of_utc=entry if entry is not None and entry < kickoff else None,
        )
    return game_meta


def _enrich_predictions_with_clv(
    settings: Settings,
    run_dir: Path,
    predictions: list[dict[str, object]],
    *,
    features: list[dict[str, object]] | None = None,
) -> None:
    """Populate real per-prediction ``clv`` from captured same-book prints.

    Mutates ``predictions`` in place. Where a comparable same-book, two-sided
    no-vig CLV exists it replaces the modelling-stage ``clv=None`` placeholder and
    clears the stale ``clv_unavailable_reason``; otherwise it records the concrete
    missingness reason from the silver join. Never raises: the pipeline must not
    fail on this informational enrichment.
    """
    try:
        from gbsv_nfl.evaluation.clv_report import per_prediction_clv

        if features is None:
            features = json.loads((run_dir / "features.json").read_text())
        game_meta = _game_meta_from_feature_rows(features)
        observations = create_observation_store(settings.gbsv_nfl_data_dir, settings=settings).all()
        outcomes = per_prediction_clv(predictions, game_meta, observations)
        for prediction in predictions:
            key = (str(prediction.get("game_id")), str(prediction.get("target")))
            outcome = outcomes.get(key)
            if outcome is None:
                continue
            prediction["clv"] = outcome.signed_clv
            if outcome.signed_clv is not None:
                prediction.pop("clv_unavailable_reason", None)
            else:
                prediction["clv_unavailable_reason"] = outcome.unavailable_reason
    except Exception as error:  # informational only; must not fail the pipeline
        typer.echo(f"CLV enrichment skipped: {type(error).__name__}: {error}", err=True)


def _apply_real_clv_metrics(
    predictions: list[dict[str, object]],
    quality_by_target: dict[str, dict[str, object]],
) -> None:
    """Recompute ``clv_mean``/``clv_median`` per target from joined CLV values.

    Keeps ``model_quality.json`` consistent with the real per-prediction CLV now
    in ``predictions.json``. Informational only: never affects promotion state.
    """
    from statistics import fmean, median

    clv_by_target: dict[str, list[float]] = {}
    for prediction in predictions:
        value = prediction.get("clv")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            clv_by_target.setdefault(str(prediction.get("target")), []).append(float(value))
    for target, quality in quality_by_target.items():
        metrics = quality.get("metrics")
        if not isinstance(metrics, dict):
            continue
        values = clv_by_target.get(target, [])
        metrics["clv_mean"] = fmean(values) if values else None
        metrics["clv_median"] = float(median(values)) if values else None
        metrics["clv_sample_n"] = len(values)


def _apply_clv_gate(
    predictions: list[dict[str, object]],
    quality_by_target: dict[str, dict[str, object]],
) -> None:
    """Evaluate the forward-CLV OR-path per target and persist a ``clv_gate`` block.

    A target whose closing-line gate FAILED is upgraded to ``CLV_CANDIDATE_QUALITY`` only
    when ``promote_clv_quality`` passes; its original closing-line blockers are kept
    under ``closing_line_blockers`` for auditability. Passing targets are untouched.
    """
    from gbsv_nfl.models.quality import promote_clv_quality

    clv_by_target: dict[str, list[float]] = {}
    for prediction in predictions:
        value = prediction.get("clv")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            clv_by_target.setdefault(str(prediction.get("target")), []).append(float(value))
    for target, quality in quality_by_target.items():
        label, gate = promote_clv_quality(clv_by_target.get(target, []))
        blockers = quality.get("quality_blockers")
        closing_failed = isinstance(blockers, list) and bool(blockers)
        gate["applied"] = bool(label is not None and closing_failed)
        quality["clv_gate"] = gate
        if not gate["applied"]:
            continue
        quality["closing_line_quality"] = quality["model_quality"]
        quality["closing_line_blockers"] = list(blockers) if isinstance(blockers, list) else []
        quality["model_quality"] = label
        quality["quality_blockers"] = []
        for prediction in predictions:
            if prediction.get("target") == target:
                prediction["model_quality"] = label
                prediction["model_quality_blockers"] = []
                prediction["promoted_via"] = "forward_clv_gate"



def _build_clv_report_payload(settings: Settings, run_dir: Path) -> dict[str, object]:
    """Build the read-only CLV report payload from a pipeline run directory.

    Shared by the ``reports clv`` command and the pipeline writer so both use one
    code path. Not a promotion gate.
    """
    from gbsv_nfl.evaluation.clv_report import build_clv_report, report_to_dict

    data_dir = settings.gbsv_nfl_data_dir
    predictions_raw = json.loads((run_dir / "predictions.json").read_text())
    if isinstance(predictions_raw, dict):
        predictions = predictions_raw.get("predictions", predictions_raw.get("rows", []))
    else:
        predictions = predictions_raw
    if not isinstance(predictions, list):
        raise RuntimeError(f"{run_dir / 'predictions.json'} does not contain a prediction list")

    features = json.loads((run_dir / "features.json").read_text())
    game_meta = _game_meta_from_feature_rows(features)

    observations = create_observation_store(data_dir).all()
    report = build_clv_report(predictions, game_meta, observations)
    return {
        "pipeline_dir": str(run_dir),
        "note": "read-only diagnostic; not a promotion gate",
        **report_to_dict(report),
    }


def _write_clv_report(settings: Settings, out_dir: Path) -> None:
    """Persist clv_report.json for a completed pipeline run; never raises."""
    try:
        payload = _build_clv_report_payload(settings, out_dir)
    except Exception as error:  # diagnostic only; must not fail the pipeline
        payload = {
            "pipeline_dir": str(out_dir),
            "note": "read-only diagnostic; not a promotion gate",
            "error": f"{type(error).__name__}: {safe_error_text(error)}",
        }
    (out_dir / "clv_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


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


if __name__ == "__main__":
    app()
