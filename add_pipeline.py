with open('src/gbsv_nfl/cli.py', 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    new_lines.append(line)
    if "ingest = typer.Typer(no_args_is_help=True)" in line:
        new_lines.append("pipeline = typer.Typer(no_args_is_help=True)\n")
    if "app.add_typer(ingest, name=\"ingest\")" in line:
        new_lines.append("app.add_typer(pipeline, name=\"pipeline\")\n")

# Now append the weekly-dry-run command
new_lines.append("""
@pipeline.command("weekly-dry-run")
def weekly_dry_run(
    season: Annotated[int, typer.Option(help="Season to dry-run")]
) -> None:
    \"\"\"Run the local weekly pipeline for dry-run testing.\"\"\"
    import json
    from datetime import UTC, datetime, timedelta
    from gbsv_nfl.settings import get_settings
    from gbsv_nfl.storage.raw import RawObjectStore
    from gbsv_nfl.storage.observations import ObservationStore
    from gbsv_nfl.providers.nflverse import NflverseSchedules
    from gbsv_nfl.providers.the_odds_api import TheOddsApi
    from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshot
    from gbsv_nfl.canonical.venues import resolve_venue
    from gbsv_nfl.providers.virtual_crossing import VirtualCrossing
    from gbsv_nfl.domain.models import GameStatus
    from gbsv_nfl.models.baseline import build_dataset, walk_forward_train_predict

    settings = get_settings()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    obs_store = ObservationStore(settings.gbsv_nfl_data_dir)

    # 1) nflverse schedule
    schedule = NflverseSchedules(raw_store).fetch(season)

    # 2) odds snapshot
    if settings.the_odds_api_key and settings.the_odds_api_key.get_secret_value():
        adapter_odds = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
        capture_next_odds_snapshot(adapter_odds, schedule.records, obs_store)

    # 3) weather: max 3 resolved venues; skip unresolved; persist raw; on API error continue
    if settings.virtual_crossing_api_key and settings.virtual_crossing_api_key.get_secret_value():
        adapter_vc = VirtualCrossing(settings.virtual_crossing_api_key.get_secret_value(), raw_store)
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
            try:
                adapter_vc.fetch_hourly(venue.latitude, venue.longitude, start, end)
            except Exception:
                pass

            weather_count += 1
            if weather_count >= 3:
                break

    # 4) features for SCHEDULED games
    # 5) score stub if 2025 artifact exists, else features only
    df = build_dataset(settings.gbsv_nfl_data_dir, season)

    preds = walk_forward_train_predict(df, "home_win")
    for p in preds:
        p["model_quality"] = "walk_forward_logistic_stub"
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

    typer.echo(f"Pipeline dry-run complete for season {season}")
""")

with open('src/gbsv_nfl/cli.py', 'w') as f:
    f.writelines(new_lines)
