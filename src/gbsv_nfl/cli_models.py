import json
from typing import Annotated

import typer

from gbsv_nfl.models.baseline import evaluate_baseline, train_baseline
from gbsv_nfl.settings import get_settings

models_app = typer.Typer(help="Train and evaluate baseline models.")
_FAMILIES = {"auto", "context", "combined", "market_implied", "blend"}
_FG_TARGETS = {"ml", "spread", "total"}
_PERIOD_TARGETS = {"1q_ml", "1q_spread", "1q_total", "1h_ml", "1h_spread", "1h_total"}
_TARGETS = _FG_TARGETS | _PERIOD_TARGETS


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
    import pandas as pd  # type: ignore[import-untyped]

    from gbsv_nfl.models.baseline import build_dataset
    from gbsv_nfl.models.score import walk_forward_score_mae

    settings = get_settings()
    frame = build_dataset(settings.gbsv_nfl_data_dir, season)
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame()
    metrics = walk_forward_score_mae(frame, season)
    typer.echo(json.dumps(metrics, indent=2))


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
        typer.Option(help="Comma-separated regression learners to compare"),
    ] = "curated_ridge,lasso_select_ridge,full_ridge,gbm_full",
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
        load_feature_frame,
        render_table,
        run_bakeoff,
        write_bakeoff,
    )
    from gbsv_nfl.models.learners import REGRESSION_LEARNERS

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
    unknown = [name for name in chosen if name not in REGRESSION_LEARNERS]
    if unknown:
        raise typer.BadParameter(f"unknown learners {unknown}; known: {REGRESSION_LEARNERS}")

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
