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
from gbsv_nfl.settings import Settings

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)
logger = logging.getLogger(__name__)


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
            "configured"
            if _is_configured(settings.virtual_crossing_api_key)
            else "not_configured"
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
        {"segment": cell.segment.value, "market": cell.market.value}
        for cell in EXPECTED_CELLS
    ]
    return _json_response({"league": "NFL", "count": len(cells), "cells": cells})
