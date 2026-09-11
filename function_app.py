"""Azure Functions HTTP surface for health and immutable NFL scope discovery."""

import json
import logging
import re
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import azure.functions as func
from pydantic import SecretStr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gbsv_nfl.domain.markets import EXPECTED_CELLS, EXPECTED_CELLS_PER_GAME
from gbsv_nfl.domain.models import (
    AvailabilityStatus,
    DecisionStatus,
    MarketState,
    complete_market_states,
)
from gbsv_nfl.evaluation.picks import DEFAULT_LOOKAHEAD_HOURS, build_today_pick_card
from gbsv_nfl.evaluation.readiness import ReadinessThresholds, evaluate_readiness
from gbsv_nfl.pipeline.board import load_latest_board, public_board_view, run_prediction_board
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import (
    hydrate_data_dir,
    hydrate_latest_board,
    open_container,
    persist_data_dir,
)
from gbsv_nfl.storage.observations import ObservationStore

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)
logger = logging.getLogger(__name__)
_DATA_UPLOAD_BLOB_PATTERN = re.compile(
    r"^(silver/odds_observations\.sqlite3|pipeline/\d{4}-\d{2}-\d{2}/"
    r"(features|model_quality|predictions)\.json)$"
)


def _is_configured(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value())


def _json_response(payload: dict[str, Any], status_code: int = 200) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps(payload, separators=(",", ":"), allow_nan=False),
        status_code=status_code,
        mimetype="application/json",
    )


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
            "production_fetch": "/fetch/nfl",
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
    """Return the latest hosted board view without capturing paid odds."""
    del req
    return _prediction_board_response()


@app.route(route="api/nfl", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def nfl_api(req: func.HttpRequest) -> func.HttpResponse:
    """Dashboard-safe NFL board alias. Does not capture paid odds."""
    del req
    return _prediction_board_response()


def _prediction_board_response() -> func.HttpResponse:
    settings = Settings()
    try:
        hydrate_latest_board(settings.gbsv_nfl_data_dir)
        board = load_latest_board(settings.gbsv_nfl_data_dir)
    except Exception:
        logger.exception("Hosted prediction board hydration failed")
        return _json_response(
            {
                "status": "UNAVAILABLE",
                "staking_policy": "PASS",
                "production_fetch": "/fetch/nfl",
                "reason": "latest board hydration failed",
            },
            status_code=503,
        )

    if board is None:
        return _json_response(
            {
                "status": "UNAVAILABLE",
                "staking_policy": "PASS",
                "production_fetch": "/fetch/nfl",
                "reason": "latest board artifact not found",
            }
        )

    view = public_board_view(board)
    return _json_response({"production_fetch": "/fetch/nfl", **view})


@app.route(route="fetch/nfl", methods=["GET", "POST"])
def fetch_nfl(req: func.HttpRequest) -> func.HttpResponse:
    """Operator-authorized paid capture path for NFL board refreshes."""
    settings = Settings()
    if not _is_configured(settings.the_odds_api_key):
        return _json_response(
            {
                "ready": False,
                "staking_policy": "PASS",
                "production_fetch": "/fetch/nfl",
                "blockers": ["THE_ODDS_API_KEY is not configured"],
            },
            status_code=503,
        )

    try:
        season = _season_from_request(req)
        capture_limit = _int_param(req, "capture_limit", settings.hosted_capture_limit)
    except ValueError as error:
        return _json_response({"error": str(error)}, status_code=400)

    try:
        result = run_prediction_board(settings, season, capture_limit=capture_limit)
        persisted_blob_count = persist_data_dir(settings.gbsv_nfl_data_dir)
    except Exception as error:
        logger.exception("Paid NFL fetch failed")
        return _json_response(
            {
                "ready": False,
                "staking_policy": "PASS",
                "production_fetch": "/fetch/nfl",
                "blockers": [f"paid NFL fetch failed: {type(error).__name__}"],
            },
            status_code=503,
        )

    return _json_response(
        {
            "ready": True,
            "staking_policy": "PASS",
            "production_fetch": "/fetch/nfl",
            "capture_limit": capture_limit,
            "persisted_blob_count": persisted_blob_count,
            **asdict(result),
        }
    )


@app.route(route="predict", methods=["GET"])
def predict(req: func.HttpRequest) -> func.HttpResponse:
    """Return fail-closed 15-cell states for a requested game based on readiness gates."""
    settings = Settings()
    game_id = (req.params.get("game_id") or "").strip()
    if not game_id:
        return _json_response({"error": "game_id query parameter is required"}, status_code=400)

    _hydrate_cloud_data(settings)
    readiness = evaluate_readiness(settings.gbsv_nfl_data_dir)
    if not readiness.ready:
        states = complete_market_states(
            game_id=game_id,
            observed={},
            unavailable_reason="readiness gates failed",
            provenance=readiness.blockers,
        )
        return _json_response(
            {
                "game_id": game_id,
                "ready": False,
                "readiness": {
                    "generated_at_utc": readiness.generated_at_utc,
                    "quote_date_utc": readiness.quote_date_utc,
                    "blockers": list(readiness.blockers),
                    "evidence": readiness.evidence,
                },
                "market_states": [_serialize_market_state(state) for state in states],
            },
            status_code=503,
        )

    observations = ObservationStore(settings.gbsv_nfl_data_dir).for_provider_timestamp_date(
        readiness.quote_date_utc
    )
    observed_by_cell: dict[tuple[Any, Any], MarketState] = {}
    for observation in observations:
        if observation.game_id != game_id:
            continue
        key = (observation.segment, observation.market)
        current = observed_by_cell.get(key)
        if current is None or (
            observation.provider_timestamp_utc > _parse_market_state_timestamp(current)
        ):
            observed_by_cell[key] = MarketState(
                game_id=game_id,
                segment=observation.segment,
                market=observation.market,
                availability=AvailabilityStatus.AVAILABLE,
                decision=DecisionStatus.PASS,
                provider=observation.provider,
                bookmaker=observation.bookmaker,
                reason="quote observed; decision model not enabled for betting actions",
                provenance=(
                    f"provider_timestamp_utc={observation.provider_timestamp_utc.isoformat()}",
                    f"raw_payload_ref={observation.raw_payload_ref}",
                ),
            )

    states = complete_market_states(
        game_id=game_id,
        observed=observed_by_cell,
        unavailable_reason="no direct quote observed for this cell on quote date",
        provenance=(f"quote_date_utc={readiness.quote_date_utc}",),
    )
    return _json_response(
        {
            "game_id": game_id,
            "ready": True,
            "readiness": {
                "generated_at_utc": readiness.generated_at_utc,
                "quote_date_utc": readiness.quote_date_utc,
                "blockers": [],
                "evidence": readiness.evidence,
            },
            "market_states": [_serialize_market_state(state) for state in states],
        }
    )


@app.route(route="picks/today", methods=["GET"])
def picks_today(req: func.HttpRequest) -> func.HttpResponse:
    """Return today's research pick card; official staking remains PASS."""
    settings = Settings()
    try:
        season = _season_from_request(req)
        lookahead_hours = _int_param(req, "lookahead_hours", DEFAULT_LOOKAHEAD_HOURS)
    except ValueError as error:
        return _json_response({"error": str(error)}, status_code=400)
    _hydrate_cloud_data(settings)
    readiness = evaluate_readiness(
        settings.gbsv_nfl_data_dir,
        thresholds=ReadinessThresholds(
            min_games_covered_today=settings.hosted_picks_min_games_covered,
            min_full_15_groups_today=settings.hosted_picks_min_full_15_groups,
            max_observation_age_hours=settings.hosted_picks_max_observation_age_hours,
        ),
    )
    if not readiness.ready:
        return _json_response(
            {
                "ready": False,
                "staking_policy": "PASS",
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": list(readiness.blockers),
            },
            status_code=503,
        )
    try:
        card = build_today_pick_card(
            settings.gbsv_nfl_data_dir,
            season=season,
            lookahead_hours=lookahead_hours,
        ).payload
    except Exception as error:
        logger.exception("Pick-card generation failed")
        return _json_response(
            {
                "ready": False,
                "staking_policy": "PASS",
                "official_bet_count": 0,
                "pick_count": 0,
                "picks": [],
                "blockers": [f"pick-card generation failed: {type(error).__name__}"],
            },
            status_code=503,
        )
    return _json_response({"ready": True, **card})


@app.route(route="data/upload", methods=["POST"])
def upload_data_artifact(req: func.HttpRequest) -> func.HttpResponse:
    """Upload allowlisted readiness artifacts using the Function managed identity."""
    settings = Settings()
    if not settings.gbsv_nfl_enable_data_upload:
        return _json_response({"error": "data upload is disabled"}, status_code=403)

    blob_name = (req.params.get("blob_name") or "").strip()
    if not _DATA_UPLOAD_BLOB_PATTERN.fullmatch(blob_name):
        return _json_response({"error": "blob_name is not allowlisted"}, status_code=400)

    payload = req.get_body()
    if not payload:
        return _json_response({"error": "request body is required"}, status_code=400)

    container = open_container()
    if container is None:
        return _json_response({"error": "blob persistence is not configured"}, status_code=503)
    container.upload_blob(blob_name, payload)
    return _json_response({"uploaded": blob_name, "bytes": len(payload)})


def _serialize_market_state(state: MarketState) -> dict[str, Any]:
    return {
        "game_id": state.game_id,
        "segment": state.segment.value,
        "market": state.market.value,
        "availability": state.availability.value,
        "decision": state.decision.value,
        "provider": state.provider,
        "bookmaker": state.bookmaker,
        "reason": state.reason,
        "provenance": list(state.provenance),
    }


def _hydrate_cloud_data(settings: Settings) -> None:
    try:
        hydrated = hydrate_data_dir(settings.gbsv_nfl_data_dir)
    except Exception:
        logger.exception("Cloud data hydration failed; predict will evaluate fail-closed")
        return
    if hydrated:
        logger.info("Hydrated %d blob-backed data files", hydrated)


def _season_from_request(req: func.HttpRequest) -> int:
    raw = req.params.get("season")
    if raw:
        season = int(raw)
        if season < 1920:
            raise ValueError("season must be 1920 or later")
        return season
    now = datetime.now(UTC)
    return now.year if now.month >= 8 else now.year - 1


def _int_param(req: func.HttpRequest, name: str, default: int) -> int:
    raw = req.params.get(name)
    if not raw:
        return default
    value = int(raw)
    if value < 1:
        raise ValueError(f"{name} must be greater than zero")
    return value


def _parse_market_state_timestamp(state: MarketState) -> datetime:
    for value in state.provenance:
        if value.startswith("provider_timestamp_utc="):
            raw = value.split("=", maxsplit=1)[1]
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return datetime.fromtimestamp(0, UTC)
