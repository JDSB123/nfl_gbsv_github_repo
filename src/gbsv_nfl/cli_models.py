import json
from typing import Annotated

import typer

from gbsv_nfl.models.baseline import evaluate_baseline, train_baseline
from gbsv_nfl.settings import get_settings

models_app = typer.Typer(help="Train and evaluate baseline models.")
_FAMILIES = {"auto", "context", "combined", "market_implied", "blend"}
_FG_TARGETS = {"ml", "spread", "total"}
_PERIOD_TARGETS = {"1h_ml", "1h_spread", "1h_total"}
_TARGETS = _FG_TARGETS | _PERIOD_TARGETS


@models_app.command("train")
def train_model(
    target: Annotated[
        str, typer.Option(help="Target: ml, spread, total, 1h_ml, 1h_spread, 1h_total")
    ],
    through_season: Annotated[int, typer.Option(help="Inclusive maximum season to train on")],
) -> None:
    lowered = target.lower()
    if "1q" in lowered:
        typer.echo("out of scope — 1Q labels exist only after a 1H bake-off lock")
        raise typer.Exit(0)
    if lowered not in _TARGETS:
        raise typer.BadParameter(
            "target must be ml, spread, total, 1h_ml, 1h_spread, or 1h_total"
        )
    target = lowered

    settings = get_settings()
    train_baseline(settings.gbsv_nfl_data_dir, target, through_season)
    typer.echo(f"Training complete for {target} through {through_season}")


@models_app.command("evaluate")
def evaluate_model(
    season: Annotated[int, typer.Option(help="Season to evaluate on")],
    target: Annotated[
        str, typer.Option(help="Target: ml, spread, total, 1h_ml, 1h_spread, 1h_total")
    ],
    family: Annotated[
        str, typer.Option(help="auto, context, combined, market_implied, or blend")
    ] = "auto",
) -> None:
    lowered = target.lower()
    if "1q" in lowered:
        typer.echo("out of scope — 1Q labels exist only after a 1H bake-off lock")
        raise typer.Exit(0)
    if lowered not in _TARGETS:
        raise typer.BadParameter(
            "target must be ml, spread, total, 1h_ml, 1h_spread, or 1h_total"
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
