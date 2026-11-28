import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from gbsv_nfl.models.baseline import evaluate_baseline, train_baseline
from gbsv_nfl.settings import get_settings

models_app = typer.Typer(help="Train and evaluate baseline models.")
_FAMILIES = {"auto", "context", "combined", "market_implied", "blend"}
_FG_TARGETS = {"ml", "spread", "total"}
_PERIOD_TARGETS = {"1q_ml", "1q_spread", "1q_total", "1h_ml", "1h_spread", "1h_total"}
_TARGETS = _FG_TARGETS | _PERIOD_TARGETS


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@models_app.command("train")
def train_model(
    target: Annotated[
        str,
        typer.Option(
            help="Target: ml, spread, total, 1q_ml, 1q_spread, 1q_total, 1h_ml, 1h_spread, 1h_total"
        ),
    ],
    through_season: Annotated[int, typer.Option(help="Inclusive maximum season to train on")],
) -> None:
    lowered = target.lower()
    if lowered not in _TARGETS:
        raise typer.BadParameter(
            "target must be ml, spread, total, 1q_ml, 1q_spread, 1q_total, "
            "1h_ml, 1h_spread, or 1h_total"
        )
    target = lowered

    settings = get_settings()
    train_baseline(settings.gbsv_nfl_data_dir, target, through_season)
    typer.echo(f"Training complete for {target} through {through_season}")


@models_app.command("evaluate")
def evaluate_model(
    season: Annotated[int, typer.Option(help="Season to evaluate on")],
    target: Annotated[
        str,
        typer.Option(
            help="Target: ml, spread, total, 1q_ml, 1q_spread, 1q_total, 1h_ml, 1h_spread, 1h_total"
        ),
    ],
    family: Annotated[
        str, typer.Option(help="auto, context, combined, market_implied, or blend")
    ] = "auto",
) -> None:
    lowered = target.lower()
    if lowered not in _TARGETS:
        raise typer.BadParameter(
            "target must be ml, spread, total, 1q_ml, 1q_spread, 1q_total, "
            "1h_ml, 1h_spread, or 1h_total"
        )
    target = lowered
    if family not in _FAMILIES:
        raise typer.BadParameter("family must be auto, context, combined, market_implied, or blend")
    if family == "market_implied" and target not in {"ml", "1h_ml"}:
        typer.echo("market_implied is moneyline-only (no-vig consensus home probability)")
        raise typer.Exit(0)
    if family == "blend" and target not in {"ml", "1h_ml"}:
        typer.echo("blend is moneyline-only (context + market_implied)")
        raise typer.Exit(0)

    settings = get_settings()
    metrics = evaluate_baseline(settings.gbsv_nfl_data_dir, target, season, family=family)
    typer.echo(json.dumps(metrics, indent=2))


@models_app.command("evaluate-score")
def evaluate_score_model(
    season: Annotated[int, typer.Option(help="Evaluation season")],
) -> None:
    """Run the registered FG score-model keep rule. Does not stake."""
    import pandas as pd

    from gbsv_nfl.models.baseline import build_dataset
    from gbsv_nfl.models.score import walk_forward_score_mae

    settings = get_settings()
    frame = build_dataset(settings.gbsv_nfl_data_dir, season)
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame()
    metrics = walk_forward_score_mae(frame, season)
    typer.echo(json.dumps(metrics, indent=2))


@models_app.command("offline-backtest")
def offline_backtest(
    manifest: Annotated[
        str,
        typer.Option(help="Explicit JSON manifest mapping seasons to immutable raw payload paths"),
    ],
    output_dir: Annotated[
        str,
        typer.Option(help="New output directory under the configured data directory"),
    ],
    min_season: Annotated[int, typer.Option(help="First inclusive season to replay")],
    max_season: Annotated[int, typer.Option(help="Last inclusive season to replay")],
    as_of_utc: Annotated[
        str,
        typer.Option(help="UTC replay cutoff, for example 2026-10-05T23:59:59+00:00"),
    ],
    use_historical_store: Annotated[
        bool,
        typer.Option(help="Read pre-kickoff lines from historical_odds_observations.sqlite3"),
    ] = False,
) -> None:
    """Run a network-free, walk-forward backtest from explicitly pinned raw inputs.

    The command neither deploys nor promotes a model. It refuses ambiguous source
    selection: every provider payload for every season must be listed in the manifest
    and its decompressed content hash is verified before normalization.
    """
    from gbsv_nfl.models.baseline import (
        REGRESSION_TARGETS,
        build_dataset,
        walk_forward_regress_predict,
        walk_forward_train_predict,
    )
    from gbsv_nfl.models.offline_replay import (
        build_offline_replay_fetchers,
        load_offline_replay_manifest,
        manifest_references,
    )
    from gbsv_nfl.models.quality import (
        classification_quality_metrics,
        promote_classification_quality,
        regression_quality_metrics,
        strict_regression_promotion,
    )

    if min_season > max_season:
        raise typer.BadParameter("min-season must not exceed max-season")
    try:
        parsed_cutoff = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00"))
    except ValueError as error:
        raise typer.BadParameter("as-of-utc must be an ISO-8601 UTC timestamp") from error
    if parsed_cutoff.utcoffset() is None:
        raise typer.BadParameter("as-of-utc must be timezone-aware")
    cutoff = parsed_cutoff.astimezone(UTC)

    settings = get_settings()
    data_dir = settings.gbsv_nfl_data_dir.resolve()
    manifest_path = Path(manifest).resolve()
    replay_output = Path(output_dir).resolve()
    if data_dir not in replay_output.parents:
        raise typer.BadParameter("output-dir must be below the configured data directory")
    if replay_output.exists():
        raise typer.BadParameter("output-dir must be new; existing evidence is immutable")

    replay_manifest = load_offline_replay_manifest(manifest_path)
    expected_seasons = set(range(min_season, max_season + 1))
    actual_seasons = set(replay_manifest.seasons)
    if actual_seasons != expected_seasons:
        raise typer.BadParameter(
            "manifest seasons must exactly match the requested inclusive range: "
            f"expected={sorted(expected_seasons)}, found={sorted(actual_seasons)}"
        )

    replay_output.mkdir(parents=True, exist_ok=False)
    fetchers = build_offline_replay_fetchers(data_dir, replay_manifest)
    frame = build_dataset(
        data_dir,
        max_season,
        min_season=min_season,
        as_of_utc=cutoff,
        fetchers=fetchers,
        use_historical_store=use_historical_store,
    )
    features_path = replay_output / "features.json"
    features_path.write_text(frame.to_json(orient="records", date_format="iso"), encoding="utf-8")

    predictions_dir = replay_output / "predictions"
    predictions_dir.mkdir()
    target_reports: dict[str, object] = {}
    classification_targets = ("home_win", "home_win_1h", "home_win_1q")
    for target in (*classification_targets, *REGRESSION_TARGETS):
        if target in REGRESSION_TARGETS:
            predictions = walk_forward_regress_predict(frame, target)
            metrics = regression_quality_metrics(predictions)
            quality, blockers = strict_regression_promotion(predictions)
        else:
            predictions = walk_forward_train_predict(frame, target)
            metrics = classification_quality_metrics(predictions)
            quality, blockers = promote_classification_quality(
                predictions,
                require_market_baseline=True,
            )
        prediction_path = predictions_dir / f"{target}.json"
        prediction_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
        target_reports[target] = {
            "prediction_path": prediction_path.relative_to(replay_output).as_posix(),
            "quality": quality,
            "promotion_blockers": list(blockers),
            "metrics": metrics,
        }

    report = {
        "schema_version": 1,
        "mode": "offline_immutable_raw_walk_forward_backtest",
        "status": "evaluation_only_not_promoted",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "as_of_utc": cutoff.isoformat(),
        "seasons": list(range(min_season, max_season + 1)),
        "raw_references": manifest_references(replay_manifest),
        "local_input_hashes": {
            "odds_observations.sqlite3": _sha256_file(
                data_dir / "silver" / "odds_observations.sqlite3"
            ),
            "weather_observations.sqlite3": _sha256_file(
                data_dir / "silver" / "weather_observations.sqlite3"
            ),
        },
        "feature_rows": len(frame),
        "source_gaps": frame.attrs.get("source_gaps", []),
        "availability_assurance": {
            "odds": (
                "provider and local-ingestion timestamps are enforced at each "
                "feature_as_of_utc and before kickoff"
            ),
            "schedule_stats_injuries_pbp": (
                "chronological prior-event selection only; the replay payload snapshot "
                "dates do not prove historical local availability for every source row"
            ),
            "eligible_for_promotion": False,
        },
        "targets": target_reports,
    }
    report_path = replay_output / "backtest_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))


@models_app.command("bakeoff")
def bakeoff_models(
    pipeline_dir: Annotated[
        str | None,
        typer.Option(
            help="Pipeline run dir with features.json; default = latest data/pipeline/<date>"
        ),
    ] = None,
    learners: Annotated[
        str,
        typer.Option(help="Comma-separated bake-off learners to compare"),
    ] = (
        "curated_ridge,core_context_ridge,pbp_augmented_ridge,lasso_select_ridge,"
        "full_ridge,gbm_full"
    ),
    no_joint: Annotated[bool, typer.Option("--no-joint", help="Skip joint score model")] = False,
    max_workers: Annotated[
        int,
        typer.Option(help="Parallel worker processes (0 = auto = CPU count; 1 = sequential)"),
    ] = 0,
    out: Annotated[
        str | None, typer.Option(help="Output JSON path; default <pipeline_dir>/bakeoff.json")
    ] = None,
) -> None:
    """Compare candidate learners against production on identical walk-forward folds.

    Read-only diagnostic: writes bakeoff.json and prints a table. Changes nothing in
    production; adoption of a variant requires a separate, recorded code change.
    """
    from pathlib import Path

    from gbsv_nfl.models.bakeoff import (
        BAKEOFF_LEARNERS,
        load_feature_frame,
        render_table,
        run_bakeoff,
        write_bakeoff,
    )

    settings = get_settings()
    if pipeline_dir is None:
        root = settings.gbsv_nfl_data_dir / "pipeline"
        candidates = sorted(p for p in root.iterdir() if (p / "features.json").exists())
        if not candidates:
            raise typer.BadParameter(f"no pipeline run with features.json under {root}")
        run_dir = candidates[-1]
    else:
        run_dir = Path(pipeline_dir)
    chosen = tuple(part.strip() for part in learners.split(",") if part.strip())
    unknown = [name for name in chosen if name not in BAKEOFF_LEARNERS]
    if unknown:
        raise typer.BadParameter(f"unknown learners {unknown}; known: {BAKEOFF_LEARNERS}")

    frame = load_feature_frame(run_dir)
    payload = run_bakeoff(
        frame,
        learners=chosen,
        include_joint=not no_joint,
        max_workers=None if max_workers <= 0 else max_workers,
    )
    payload["pipeline_dir"] = str(run_dir)
    out_path = Path(out) if out else run_dir / "bakeoff.json"
    write_bakeoff(payload, out_path)
    typer.echo(render_table(payload))
    typer.echo(f"wrote {out_path}")
