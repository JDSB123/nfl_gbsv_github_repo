import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import azure.functions as func
import pytest

from function_app import health, picks_today, predict, scope, upload_data_artifact
from gbsv_nfl.evaluation.readiness import ReadinessReport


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


def test_predict_requires_game_id_query_param() -> None:
    request = func.HttpRequest(method="GET", url="https://localhost/api/predict", body=b"")
    response = predict(request)
    body = json.loads(response.get_body())
    assert response.status_code == 400
    assert "game_id" in body["error"]


def test_predict_is_fail_closed_when_readiness_gates_fail() -> None:
    with patch("function_app.evaluate_readiness") as mock_readiness:
        mock_readiness.return_value = ReadinessReport(
            ready=False,
            generated_at_utc="2026-09-09T12:00:00+00:00",
            quote_date_utc="2026-09-09",
            blockers=("test blocker",),
            evidence={},
        )
        request = func.HttpRequest(
            method="GET",
            url="https://localhost/api/predict?game_id=test-game",
            params={"game_id": "test-game"},
            body=b"",
        )
        response = predict(request)
        body = json.loads(response.get_body())
        assert response.status_code == 503
        assert body["ready"] is False
        assert len(body["market_states"]) == 15
        assert all(row["availability"] == "UNAVAILABLE" for row in body["market_states"])


@patch("function_app.evaluate_readiness")
@patch("function_app.hydrate_data_dir")
def test_predict_ready_path_returns_market_states(
    mock_hydrate: MagicMock,
    mock_readiness: MagicMock, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    mock_readiness.return_value = ReadinessReport(
        ready=True,
        generated_at_utc="2026-09-09T12:00:00+00:00",
        quote_date_utc="2026-09-09",
        blockers=(),
        evidence={},
    )

    request = func.HttpRequest(
        method="GET",
        url="https://localhost/api/predict?game_id=test-game",
        params={"game_id": "test-game"},
        body=b"",
    )
    response = predict(request)
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["ready"] is True
    assert len(body["market_states"]) == 15
    mock_hydrate.assert_called_once()


def test_upload_data_artifact_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GBSV_NFL_ENABLE_DATA_UPLOAD", raising=False)
    request = func.HttpRequest(
        method="POST",
        url="https://localhost/data/upload?blob_name=silver/odds_observations.sqlite3",
        params={"blob_name": "silver/odds_observations.sqlite3"},
        body=b"payload",
    )

    response = upload_data_artifact(request)
    body = json.loads(response.get_body())

    assert response.status_code == 403
    assert body["error"] == "data upload is disabled"


def test_upload_data_artifact_rejects_unlisted_blob(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GBSV_NFL_ENABLE_DATA_UPLOAD", "true")
    request = func.HttpRequest(
        method="POST",
        url="https://localhost/data/upload?blob_name=raw/secret.txt",
        params={"blob_name": "raw/secret.txt"},
        body=b"payload",
    )

    response = upload_data_artifact(request)
    body = json.loads(response.get_body())

    assert response.status_code == 400
    assert body["error"] == "blob_name is not allowlisted"


@patch("function_app.open_container")
def test_upload_data_artifact_uploads_allowlisted_blob(
    mock_open_container: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GBSV_NFL_ENABLE_DATA_UPLOAD", "true")
    container = MagicMock()
    mock_open_container.return_value = container
    request = func.HttpRequest(
        method="POST",
        url="https://localhost/data/upload?blob_name=pipeline/2026-09-09/predictions.json",
        params={"blob_name": "pipeline/2026-09-09/predictions.json"},
        body=b"[]",
    )

    response = upload_data_artifact(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body == {"uploaded": "pipeline/2026-09-09/predictions.json", "bytes": 2}
    container.upload_blob.assert_called_once_with("pipeline/2026-09-09/predictions.json", b"[]")


def test_picks_today_returns_fail_closed_when_readiness_fails() -> None:
    with patch("function_app.evaluate_readiness") as mock_readiness:
        mock_readiness.return_value = ReadinessReport(
            ready=False,
            generated_at_utc="2026-09-09T12:00:00+00:00",
            quote_date_utc="2026-09-09",
            blockers=("test blocker",),
            evidence={},
        )
        request = func.HttpRequest(
            method="GET",
            url="https://localhost/picks/today?season=2026",
            params={"season": "2026"},
            body=b"",
        )

        response = picks_today(request)
        body = json.loads(response.get_body())

    assert response.status_code == 503
    assert body["ready"] is False
    assert body["staking_policy"] == "PASS"
    assert body["official_bet_count"] == 0
    assert body["blockers"] == ["test blocker"]


@patch("function_app.build_today_pick_card")
@patch("function_app.evaluate_readiness")
@patch("function_app.hydrate_data_dir")
def test_picks_today_returns_research_card(
    mock_hydrate: MagicMock,
    mock_readiness: MagicMock,
    mock_card: MagicMock,
) -> None:
    mock_readiness.return_value = ReadinessReport(
        ready=True,
        generated_at_utc="2026-09-09T12:00:00+00:00",
        quote_date_utc="2026-09-09",
        blockers=(),
        evidence={},
    )
    mock_card.return_value.payload = {
        "staking_policy": "PASS",
        "official_bet_count": 0,
        "tracking_leans": [],
        "games": [],
    }
    request = func.HttpRequest(
        method="GET",
        url="https://localhost/picks/today?season=2026&lookahead_hours=24",
        params={"season": "2026", "lookahead_hours": "24"},
        body=b"",
    )

    response = picks_today(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["ready"] is True
    assert body["staking_policy"] == "PASS"
    assert body["official_bet_count"] == 0
    mock_hydrate.assert_called_once()
    mock_card.assert_called_once()
