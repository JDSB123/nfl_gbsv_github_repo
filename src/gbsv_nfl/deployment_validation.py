"""Read-only release checks, separate from model promotion and staking policy."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from typing import Any

from gbsv_nfl.domain.markets import EXPECTED_CELLS, EXPECTED_CELLS_PER_GAME

_HASH = re.compile(r"[0-9a-f]{64}\Z")


def _timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} is missing")
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{label} is not an ISO timestamp") from error
    if stamp.utcoffset() is None:
        raise ValueError(f"{label} is not timezone-aware")
    return stamp.astimezone(UTC)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _cells_match(cells: Any) -> bool:
    if not isinstance(cells, list) or len(cells) != EXPECTED_CELLS_PER_GAME:
        return False
    if any(not isinstance(cell, dict) for cell in cells):
        return False
    # Compare exact scope, not just the number of distinct arbitrary pairs.
    return {(cell.get("segment"), cell.get("market")) for cell in cells} == {
        (cell.segment.value, cell.market.value) for cell in EXPECTED_CELLS
    }


def _usable_prediction(prediction: Any) -> bool:
    if not isinstance(prediction, dict) or not prediction.get("model_id"):
        return False
    ensemble = prediction.get("ensemble")
    if not isinstance(ensemble, dict):
        return False
    fields = ("home_points", "away_points", "home_margin", "total", "home_win_prob")
    if any(not _number(ensemble.get(field)) for field in fields):
        return False
    return bool(
        ensemble["home_points"] >= 0
        and ensemble["away_points"] >= 0
        and ensemble["total"] >= 0
        and 0 <= ensemble["home_win_prob"] <= 1
    )


def _validate_board(
    board: dict[str, Any],
    label: str,
    *,
    now: datetime,
    expected_revision: str,
    expected_release: dict[str, Any],
    max_board_age_seconds: int,
    max_quote_age_seconds: int,
) -> dict[str, Any]:
    _validate_release_identity(
        board.get("release"),
        label=label,
        expected_revision=expected_revision,
        expected_release=expected_release,
    )
    if board.get("production_fetch") != "/fetch/nfl":
        raise ValueError(f"{label} does not identify the production fetch route")
    if board.get("staking_policy") != "PASS":
        raise ValueError(f"{label} staking_policy must remain PASS")
    if board.get("status") != "AVAILABLE":
        raise ValueError(f"{label} is unavailable")
    if board.get("expected_cells_per_game") != EXPECTED_CELLS_PER_GAME:
        raise ValueError(f"{label} lost the 15-cell scope")
    generated = _timestamp(board.get("generated_at_utc"), f"{label} generated_at_utc")
    age_seconds = (now - generated).total_seconds()
    if board.get("freshness") != "FRESH" or not -60 <= age_seconds <= max_board_age_seconds:
        raise ValueError(f"{label} board is stale or has an invalid generation timestamp")
    if not board.get("model_version") or not board.get("run_id"):
        raise ValueError(f"{label} has no model/run provenance")
    games = board.get("quoted_games")
    if not isinstance(games, list) or not games:
        raise ValueError(f"{label} contains no games")
    usable_games = 0
    fresh_quotes = 0
    for game in games:
        if not isinstance(game, dict):
            raise ValueError(f"{label} contains a malformed game")
        kickoff = _timestamp(game.get("kickoff_utc"), f"{label} kickoff_utc")
        if kickoff <= now:
            continue
        cells = game.get("cells")
        if cells is not None and not _cells_match(cells):
            raise ValueError(f"{label} game cells do not match the 15-cell scope")
        if not _usable_prediction(game.get("prediction")) or not isinstance(cells, list):
            continue
        game_fresh_quotes = 0
        for cell in cells:
            if cell.get("availability") != "AVAILABLE":
                continue
            price = cell.get("american_price")
            if not cell.get("bookmaker") or not _number(price) or abs(price) < 100:
                continue
            try:
                observed = _timestamp(cell.get("quote_timestamp_utc"), f"{label} quote timestamp")
            except ValueError:
                continue
            quote_age = (now - observed).total_seconds()
            if -60 <= quote_age <= max_quote_age_seconds and observed < kickoff:
                game_fresh_quotes += 1
        if game_fresh_quotes:
            usable_games += 1
            fresh_quotes += game_fresh_quotes
    if not usable_games:
        raise ValueError(
            f"{label} has no future game with usable predictions and fresh quoted odds"
        )
    return {
        "status": "AVAILABLE",
        "source_revision": expected_revision,
        "board_age_seconds": int(age_seconds),
        "usable_future_games": usable_games,
        "fresh_quoted_cells": fresh_quotes,
        "model_version": board["model_version"],
        "run_id": board["run_id"],
    }


def _validate_release_identity(
    release: Any,
    *,
    label: str,
    expected_revision: str,
    expected_release: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(release, dict) or release.get("status") != "VERIFIED":
        raise ValueError(f"{label} has no verified bundled release provenance")
    if not re.fullmatch(r"[0-9a-f]{40}", expected_revision):
        raise ValueError("expected source revision is invalid")
    if (
        release.get("source_revision") != expected_revision
        or expected_release.get("source_revision") != expected_revision
    ):
        raise ValueError(f"{label} was not produced by the expected source revision")
    for field in ("requirements_sha256", "uv_lock_sha256", "source_tree_sha256"):
        digest = release.get(field)
        if (
            not isinstance(digest, str)
            or not _HASH.fullmatch(digest)
            or digest != expected_release.get(field)
        ):
            raise ValueError(f"{label} {field} does not match the validated package")
    return dict(release)


def validate_release_health(
    health: dict[str, Any],
    *,
    expected_revision: str,
    expected_release: dict[str, Any],
) -> dict[str, Any]:
    """Check the worker before requesting an explicit zero-capture board rebuild."""
    if health.get("status") != "alive" or health.get("serving_readiness") != "not_evaluated":
        raise ValueError("health must report liveness without claiming model readiness")
    if health.get("expected_cells_per_game") != EXPECTED_CELLS_PER_GAME:
        raise ValueError("health lost the 15-cell scope")
    if health.get("production_fetch") != "/fetch/nfl":
        raise ValueError("health does not identify the production fetch route")
    return _validate_release_identity(
        health.get("release"),
        label="worker",
        expected_revision=expected_revision,
        expected_release=expected_release,
    )


def validate_deployment_payloads(
    health: dict[str, Any],
    scope: dict[str, Any],
    predictions: dict[str, Any],
    nfl_api: dict[str, Any],
    *,
    expected_revision: str,
    expected_release: dict[str, Any],
    now_utc: datetime | None = None,
    max_board_age_seconds: int = 8 * 3600,
    max_quote_age_seconds: int = 8 * 3600,
) -> dict[str, Any]:
    """Require usable fresh research data; this does not authorize betting."""
    now = now_utc or datetime.now(UTC)
    if now.utcoffset() is None:
        raise ValueError("verification time must be timezone-aware")
    now = now.astimezone(UTC)
    if max_board_age_seconds <= 0 or max_quote_age_seconds <= 0:
        raise ValueError("freshness limits must be positive")
    release = validate_release_health(
        health, expected_revision=expected_revision, expected_release=expected_release
    )
    if scope.get("count") != EXPECTED_CELLS_PER_GAME or not _cells_match(scope.get("cells")):
        raise ValueError("scope does not match the exact 15 segment-market pairs")
    results = {
        label: _validate_board(
            board,
            label,
            now=now,
            expected_revision=expected_revision,
            expected_release=expected_release,
            max_board_age_seconds=max_board_age_seconds,
            max_quote_age_seconds=max_quote_age_seconds,
        )
        for label, board in (("predictions", predictions), ("api_nfl", nfl_api))
    }
    return {
        "source_revision": expected_revision,
        "source_tree_sha256": release["source_tree_sha256"],
        "scope_count": EXPECTED_CELLS_PER_GAME,
        "staking_policy": "PASS",
        **results,
    }
