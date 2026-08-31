import json
from pathlib import Path

from typing import cast

import azure.functions as func
import pytest

from function_app import board_timer, health, predictions, scope


def _request(route: str) -> func.HttpRequest:
    return func.HttpRequest(
        method="GET",
        url=f"https://localhost/api/{route}",
        body=b"",
    )


def test_health_is_secret_safe_and_reports_invariant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    monkeypatch.delenv("VIRTUAL_CROSSING_API_KEY", raising=False)
    response = health(_request("health"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body == {
        "status": "ready",
        "service": "gbsv-nfl",
        "environment": "dev",
        "expected_cells_per_game": 15,
        "providers": {
            "the_odds_api": "not_configured",
            "virtual_crossing": "not_configured",
        },
    }


def test_scope_returns_exactly_15_unique_nfl_cells() -> None:
    response = scope(_request("scope"))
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
    response = predictions(_request("predictions"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["status"] == "UNAVAILABLE"
    assert body["expected_cells_per_game"] == 15
    assert body["staking_policy"] == "PASS"


def test_board_timer_is_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GBSV_NFL_ENABLE_BOARD_TIMER", raising=False)
    timer = type("Timer", (), {"past_due": False})()
    board_timer(cast(func.TimerRequest, timer))
