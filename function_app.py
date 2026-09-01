"""Azure Functions HTTP surface for health and immutable NFL scope discovery."""

import json
import logging
import sys
from pathlib import Path
from typing import Any

import azure.functions as func
from pydantic import SecretStr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gbsv_nfl.domain.markets import EXPECTED_CELLS, EXPECTED_CELLS_PER_GAME
from gbsv_nfl.pipeline.board import load_latest_board
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import hydrate_data_dir, hydrate_latest_board, persist_data_dir

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)
logger = logging.getLogger(__name__)

HOSTED_CAPTURE_LIMIT = 1


def _is_configured(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value())


def _json_response(payload: dict[str, Any], status_code: int = 200) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps(payload, separators=(",", ":")),
        status_code=status_code,
        mimetype="application/json",
    )


@app.route(route="health", methods=["GET"])
def health(req: func.HttpRequest) -> func.HttpResponse:
    """Return a secret-safe readiness response without probing paid providers."""
    del req
    settings = Settings()
    providers = {
        "the_odds_api": (
            "configured" if _is_configured(settings.the_odds_api_key) else "not_configured"
        ),
        "virtual_crossing": (
            "configured" if _is_configured(settings.virtual_crossing_api_key) else "not_configured"
        ),
    }
    logger.info("Health request completed; expected_cells=%d", EXPECTED_CELLS_PER_GAME)
    return _json_response(
        {
            "status": "ready",
            "service": "gbsv-nfl",
            "environment": settings.gbsv_nfl_env,
            "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
            "providers": providers,
        }
    )


@app.route(route="scope", methods=["GET"])
def scope(req: func.HttpRequest) -> func.HttpResponse:
    """Return all and only the immutable 15 segment-market cells."""
    del req
    cells = [
        {"segment": cell.segment.value, "market": cell.market.value} for cell in EXPECTED_CELLS
    ]
    return _json_response({"league": "NFL", "count": len(cells), "cells": cells})


@app.route(route="predictions", methods=["GET"])
def predictions(req: func.HttpRequest) -> func.HttpResponse:
    """Return the latest board metadata. Missing artifact is explicit UNAVAILABLE."""
    del req
    settings = Settings()
    payload = load_latest_board(settings.gbsv_nfl_data_dir)
    if payload is None:
        hydrate_latest_board(settings.gbsv_nfl_data_dir)
        payload = load_latest_board(settings.gbsv_nfl_data_dir)
    if payload is None:
        return _json_response(
            {
                "status": "UNAVAILABLE",
                "reason": "no board artifact in data dir",
                "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
                "staking_policy": "PASS",
            }
        )
    return _json_response(
        {
            "status": "AVAILABLE",
            "staking_policy": payload.get("staking_policy", "PASS"),
            "model_version": payload.get("model_version"),
            "run_id": payload.get("run_id"),
            "season": payload.get("season"),
            "game_count": payload.get("game_count"),
            "board_sha256": payload.get("board_sha256"),
            "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
        }
    )


@app.timer_trigger(
    schedule="0 0 16 * * 2-0",
    arg_name="timer",
    run_on_startup=False,
)
def board_timer(timer: func.TimerRequest) -> None:
    """Daily slate job. Capture is one paid event; observations persist to blob."""
    del timer
    settings = Settings()
    if not settings.gbsv_nfl_enable_board_timer:
        logger.info("board timer disabled; set GBSV_NFL_ENABLE_BOARD_TIMER=true to enable")
        return
    from datetime import UTC, datetime

    from gbsv_nfl.pipeline.board import run_prediction_board

    hydrate_data_dir(settings.gbsv_nfl_data_dir)
    now = datetime.now(UTC)
    season = now.year if now.month >= 8 else now.year - 1
    result = run_prediction_board(settings, season, capture_limit=HOSTED_CAPTURE_LIMIT)
    persist_data_dir(settings.gbsv_nfl_data_dir)
    logger.info(
        "board timer wrote run_id=%s games=%s sha=%s",
        result.run_id,
        result.game_count,
        result.board_sha256,
    )
