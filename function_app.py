"""Azure Functions HTTP surface. The only production fetch is /fetch/nfl."""

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import azure.functions as func
from pydantic import SecretStr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gbsv_nfl.domain.markets import EXPECTED_CELLS, EXPECTED_CELLS_PER_GAME
from gbsv_nfl.logging_redact import install_log_redaction
from gbsv_nfl.pipeline.board import load_latest_board, public_board_view, run_prediction_board
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import hydrate_data_dir, hydrate_latest_board, persist_data_dir

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)
logger = logging.getLogger(__name__)
install_log_redaction()

HOSTED_CAPTURE_LIMIT = 1
PRODUCTION_FETCH_PATH = "/fetch/nfl"


def _is_configured(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value())


def _json_response(payload: dict[str, Any], status_code: int = 200) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps(payload, separators=(",", ":")),
        status_code=status_code,
        mimetype="application/json",
    )


def _unavailable_fetch(reason: str) -> dict[str, Any]:
    return {
        "status": "UNAVAILABLE",
        "reason": reason,
        "fetch": "nfl",
        "production_fetch": PRODUCTION_FETCH_PATH,
        "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
        "staking_policy": "PASS",
    }


def _season(now: datetime) -> int:
    return now.year if now.month >= 8 else now.year - 1


def run_production_fetch(settings: Settings) -> dict[str, Any]:
    """Paid Odds API capture + board persist. Call only from /fetch/nfl."""
    hydrate_data_dir(settings.gbsv_nfl_data_dir)
    now = datetime.now(UTC)
    result = run_prediction_board(settings, _season(now), capture_limit=HOSTED_CAPTURE_LIMIT)
    persist_data_dir(settings.gbsv_nfl_data_dir)
    payload = load_latest_board(settings.gbsv_nfl_data_dir)
    if payload is None:
        body = _unavailable_fetch("board was not written")
        body["run_id"] = result.run_id
        return body
    view = public_board_view(payload)
    view["fetch"] = "nfl"
    view["production_fetch"] = PRODUCTION_FETCH_PATH
    return view


@app.route(route="api/health", methods=["GET"])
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
            "production_fetch": PRODUCTION_FETCH_PATH,
            "providers": providers,
        }
    )


@app.route(route="api/scope", methods=["GET"])
def scope(req: func.HttpRequest) -> func.HttpResponse:
    """Return all and only the immutable 15 segment-market cells."""
    del req
    cells = [
        {"segment": cell.segment.value, "market": cell.market.value} for cell in EXPECTED_CELLS
    ]
    return _json_response({"league": "NFL", "count": len(cells), "cells": cells})


@app.route(route="api/predictions", methods=["GET"])
def predictions(req: func.HttpRequest) -> func.HttpResponse:
    """Read the latest board. Never captures provider odds."""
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
                "production_fetch": PRODUCTION_FETCH_PATH,
            }
        )
    view = public_board_view(payload)
    view["production_fetch"] = PRODUCTION_FETCH_PATH
    return _json_response(view)


@app.route(route="fetch/nfl", methods=["GET", "POST"])
def fetch_nfl(req: func.HttpRequest) -> func.HttpResponse:
    """The only production fetch. Captures one paid event and persists the board."""
    del req
    settings = Settings()
    if not _is_configured(settings.the_odds_api_key):
        return _json_response(_unavailable_fetch("THE_ODDS_API_KEY is not configured"))
    logger.info("production fetch started path=%s", PRODUCTION_FETCH_PATH)
    view = run_production_fetch(settings)
    logger.info(
        "production fetch completed status=%s run_id=%s",
        view.get("status"),
        view.get("run_id"),
    )
    return _json_response(view)


@app.timer_trigger(
    schedule="0 0 16 * * 2-0",
    arg_name="timer",
    run_on_startup=False,
)
def board_timer(timer: func.TimerRequest) -> None:
    """Timer is not a production fetch. Paid capture lives only at /fetch/nfl."""
    del timer
    logger.info("board timer refuses capture; production fetch is %s", PRODUCTION_FETCH_PATH)
