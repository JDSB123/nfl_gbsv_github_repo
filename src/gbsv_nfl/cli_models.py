import json
from typing import Annotated

import typer

from gbsv_nfl.models.baseline import evaluate_baseline, train_baseline
from gbsv_nfl.settings import get_settings

models_app = typer.Typer(help="Train and evaluate baseline models.")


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
) -> None:
    if "1q" in target.lower() or "1h" in target.lower():
        typer.echo("out of scope — insufficient quoted history")
        raise typer.Exit(0)
    if target not in {"ml", "spread", "total"}:
        raise typer.BadParameter("target must be ml, spread, or total")

    settings = get_settings()
    metrics = evaluate_baseline(settings.gbsv_nfl_data_dir, target, season)
    typer.echo(json.dumps(metrics, indent=2))
