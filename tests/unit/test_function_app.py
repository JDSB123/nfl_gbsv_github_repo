import json
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import azure.functions as func
import pytest

from function_app import board_timer, fetch_nfl, health, predictions, scope


def _request(route: str, method: str = "GET") -> func.HttpRequest:
    return func.HttpRequest(
        method=method,
        url=f"https://localhost/{route}",
        body=b"",
    )


def test_health_is_secret_safe_and_reports_invariant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    monkeypatch.delenv("VIRTUAL_CROSSING_API_KEY", raising=False)
    response = health(_request("api/health"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body == {
        "status": "ready",
        "service": "gbsv-nfl",
        "environment": "dev",
        "expected_cells_per_game": 15,
        "production_fetch": "/fetch/nfl",
        "providers": {
            "the_odds_api": "not_configured",
            "virtual_crossing": "not_configured",
        },
    }


def test_scope_returns_exactly_15_unique_nfl_cells() -> None:
    response = scope(_request("api/scope"))
    body = json.loads(response.get_body())
    cells = {(cell["segment"], cell["market"]) for cell in body["cells"]}
    assert response.status_code == 200
    assert body["league"] == "NFL"
    assert body["count"] == 15
    assert len(cells) == 15


def test_predictions_without_board_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBSV_NFL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("AzureWebJobsStorage__accountName", raising=False)
    monkeypatch.delenv("GBSV_NFL_BLOB_CONTAINER", raising=False)
    response = predictions(_request("api/predictions"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["status"] == "UNAVAILABLE"
    assert body["expected_cells_per_game"] == 15
    assert body["staking_policy"] == "PASS"
    assert body["production_fetch"] == "/fetch/nfl"


def test_predictions_does_not_run_a_paid_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBSV_NFL_DATA_DIR", str(tmp_path / "data"))
    run_board = MagicMock()
    monkeypatch.setattr("function_app.run_prediction_board", run_board)
    monkeypatch.setattr("function_app.run_production_fetch", MagicMock())
    predictions(_request("api/predictions"))
    run_board.assert_not_called()


def test_predictions_hydrates_latest_board_from_blob(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBSV_NFL_DATA_DIR", str(data_dir))

    def _hydrate(target: Path) -> bool:
        latest = target / "predictions" / "latest.json"
        latest.parent.mkdir(parents=True, exist_ok=True)
        latest.write_text(
            json.dumps(
                {
                    "staking_policy": "PASS",
                    "model_version": "pred-v1.0.0",
                    "run_id": "20260901T160000Z",
                    "season": 2026,
                    "game_count": 16,
                    "board_sha256": "abc",
                }
            ),
            encoding="utf-8",
        )
        return True

    monkeypatch.setattr("function_app.hydrate_latest_board", _hydrate)
    response = predictions(_request("api/predictions"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["status"] == "AVAILABLE"
    assert body["staking_policy"] == "PASS"
    assert body["model_version"] == "pred-v1.0.0"
    assert body["game_count"] == 16
    assert body["quoted_cell_games"] == 0
    assert body["quoted_games"] == []
    assert body["expected_cells_per_game"] == 15
    assert body["production_fetch"] == "/fetch/nfl"


def test_predictions_includes_captured_game_cells(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    latest = data_dir / "predictions" / "latest.json"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(
        json.dumps(
            {
                "staking_policy": "PASS",
                "model_version": "pred-v1.0.0",
                "run_id": "20260901T200707Z",
                "season": 2026,
                "game_count": 1,
                "board_sha256": "abc",
                "capture": {"game_id": "game-1", "observed_count": 9, "inserted_count": 9},
                "games": [
                    {
                        "game": {
                            "game_id": "game-1",
                            "week": 1,
                            "home_team_id": "SEA",
                            "away_team_id": "NE",
                        },
                        "quoted_cell_count": 9,
                        "cells": [
                            {
                                "segment": "FG",
                                "market": "spread",
                                "availability": "AVAILABLE",
                                "decision": "PASS",
                                "clv": None,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBSV_NFL_DATA_DIR", str(data_dir))
    monkeypatch.delenv("AzureWebJobsStorage__accountName", raising=False)
    monkeypatch.delenv("GBSV_NFL_BLOB_CONTAINER", raising=False)
    response = predictions(_request("api/predictions"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["capture"]["game_id"] == "game-1"
    assert body["quoted_cell_games"] == 1
    assert body["quoted_games"][0]["cells"][0]["decision"] == "PASS"
    assert body["quoted_games"][0]["cells"][0]["clv"] is None


def test_fetch_nfl_is_unavailable_without_odds_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    run_fetch = MagicMock()
    monkeypatch.setattr("function_app.run_production_fetch", run_fetch)
    response = fetch_nfl(_request("fetch/nfl", method="POST"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["status"] == "UNAVAILABLE"
    assert body["fetch"] == "nfl"
    assert body["production_fetch"] == "/fetch/nfl"
    assert body["staking_policy"] == "PASS"
    run_fetch.assert_not_called()


def test_fetch_nfl_is_the_only_paid_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-key")
    monkeypatch.setenv("GBSV_NFL_DATA_DIR", str(tmp_path / "data"))
    hydrate = MagicMock(return_value=0)
    persist = MagicMock(return_value=2)
    result = MagicMock(run_id="run", game_count=16, board_sha256="abc")
    run_board = MagicMock(return_value=result)
    latest = tmp_path / "data" / "predictions" / "latest.json"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(
        json.dumps(
            {
                "staking_policy": "PASS",
                "model_version": "pred-v1.0.0",
                "run_id": "run",
                "season": 2026,
                "game_count": 16,
                "board_sha256": "abc",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("function_app.hydrate_data_dir", hydrate)
    monkeypatch.setattr("function_app.persist_data_dir", persist)
    monkeypatch.setattr("function_app.run_prediction_board", run_board)
    response = fetch_nfl(_request("fetch/nfl", method="POST"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["fetch"] == "nfl"
    assert body["production_fetch"] == "/fetch/nfl"
    assert body["status"] == "AVAILABLE"
    assert body["staking_policy"] == "PASS"
    hydrate.assert_called_once()
    persist.assert_called_once()
    assert run_board.call_args.kwargs["capture_limit"] == 1


def test_board_timer_never_captures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBSV_NFL_ENABLE_BOARD_TIMER", "true")
    run_board = MagicMock()
    run_fetch = MagicMock()
    monkeypatch.setattr("function_app.run_prediction_board", run_board)
    monkeypatch.setattr("function_app.run_production_fetch", run_fetch)
    timer = type("Timer", (), {"past_due": False})()
    board_timer(cast(func.TimerRequest, timer))
    run_board.assert_not_called()
    run_fetch.assert_not_called()
