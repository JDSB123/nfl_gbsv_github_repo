import json
from typing import Annotated

import typer

from gbsv_nfl.models.baseline import evaluate_baseline, train_baseline
from gbsv_nfl.settings import get_settings

models_app = typer.Typer(help="Train and evaluate baseline models.")
_FAMILIES = {"auto", "context", "combined", "market_implied", "blend"}


@models_app.command("train")
def train_model(
    target: Annotated[str, typer.Option(help="Target: ml, spread, or total")],
    through_season: Annotated[int, typer.Option(help="Inclusive maximum season to train on")],
) -> None:
    if "1q" in target.lower() or "1h" in target.lower():
        typer.echo("out of scope — insufficient quoted history")
        raise typer.Exit(0)
    if target not in {"ml", "spread", "total"}:
        raise typer.BadParameter("target must be ml, spread, or total")

    settings = get_settings()
    train_baseline(settings.gbsv_nfl_data_dir, target, through_season)
    typer.echo(f"Training complete for {target} through {through_season}")


@models_app.command("evaluate")
def evaluate_model(
    season: Annotated[int, typer.Option(help="Season to evaluate on")],
    target: Annotated[str, typer.Option(help="Target: ml, spread, or total")],
    family: Annotated[
        str, typer.Option(help="auto, context, combined, market_implied, or blend")
    ] = "auto",
) -> None:
    if "1q" in target.lower() or "1h" in target.lower():
        typer.echo("out of scope — insufficient quoted history")
        raise typer.Exit(0)
    if target not in {"ml", "spread", "total"}:
        raise typer.BadParameter("target must be ml, spread, or total")
    if family not in _FAMILIES:
        raise typer.BadParameter("family must be auto, context, combined, market_implied, or blend")
    if family == "market_implied" and target != "ml":
        typer.echo("market_implied is moneyline-only (no-vig consensus home probability)")
        raise typer.Exit(0)
    if family == "blend" and target != "ml":
        typer.echo("blend is moneyline-only (context + market_implied)")
        raise typer.Exit(0)

    settings = get_settings()
    metrics = evaluate_baseline(settings.gbsv_nfl_data_dir, target, season, family=family)
    typer.echo(json.dumps(metrics, indent=2))
