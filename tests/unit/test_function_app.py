import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import azure.functions as func
import pytest

from function_app import (
    api_nfl_fetch,
    fetch_nfl,
    health,
    nfl_api,
    nfl_model_diagnostics,
    nfl_picks,
    picks_today,
    predict,
    predictions,
    scope,
    upload_data_artifact,
)
from gbsv_nfl.evaluation.readiness_strict import ReadinessReport
from gbsv_nfl.pipeline.board import BoardRunResult
from gbsv_nfl.settings import get_settings

# Test-only board identity: a READY response needs readiness and the card to name the
# same board (BOARD_SNAPSHOT_MISMATCH otherwise).
_TEST_BOARD_IDENTITY = {
    "run_id": "test-only-board-run",
    "generated_at_utc": "2026-09-09T11:00:00+00:00",
    "board_sha256": None,
}
_READY_BOARD_EVIDENCE = {"board": {"identity": dict(_TEST_BOARD_IDENTITY)}}
_CARD_BOARD_SOURCE = {"source_artifacts": {"board_identity": dict(_TEST_BOARD_IDENTITY)}}


def _ready_report() -> ReadinessReport:
    return ReadinessReport(
        ready=True,
        generated_at_utc="2026-09-09T12:00:00+00:00",
        quote_date_utc="2026-09-09",
        blockers=(),
        evidence={
            "serving_window": {
                "start_utc": "2026-09-09T04:00:00+00:00",
                "end_utc": "2026-09-09T12:00:00+00:00",
            },
            **_READY_BOARD_EVIDENCE,
        },
    )


def _request(route: str) -> func.HttpRequest:
    return func.HttpRequest(
        method="GET",
        url=f"https://localhost/api/{route}",
        body=b"",
    )


def _current_pick_row(decision: str) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "game_id": "test-only-game",
        "segment": "FG",
        "market": "spread",
        "decision": decision,
        "kickoff_utc": (now + timedelta(hours=1)).isoformat(),
        "market_quote_asof_utc": now.isoformat(),
    }


def test_health_is_secret_safe_and_reports_invariant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    monkeypatch.delenv("VIRTUAL_CROSSING_API_KEY", raising=False)
    expected_release = {"status": "UNAVAILABLE", "reason": "test-only metadata absent"}
    monkeypatch.setattr("function_app.load_release_metadata", lambda: expected_release)
    response = health(_request("health"))
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body == {
        "status": "alive",
        "serving_readiness": "not_evaluated",
        "service": "gbsv-nfl",
        "environment": "dev",
        "expected_cells_per_game": 15,
        "production_fetch": "/fetch/nfl",
        "release": expected_release,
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


@patch("function_app.load_latest_board")
@patch("function_app.hydrate_latest_board")
def test_predictions_returns_unavailable_without_latest_board(
    mock_hydrate: MagicMock,
    mock_load_board: MagicMock,
) -> None:
    mock_hydrate.return_value = False
    mock_load_board.return_value = None

    response = predictions(_request("predictions"))
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body == {
        "status": "UNAVAILABLE",
        "staking_policy": "PASS",
        "production_fetch": "/fetch/nfl",
        "reason": "latest board artifact not found",
    }
    mock_hydrate.assert_called_once()
    mock_load_board.assert_called_once()


@patch("function_app.public_board_view")
@patch("function_app.load_latest_board")
@patch("function_app.hydrate_latest_board")
def test_predictions_returns_public_board_without_capture(
    mock_hydrate: MagicMock,
    mock_load_board: MagicMock,
    mock_public_view: MagicMock,
) -> None:
    board = {"run_id": "board-1"}
    mock_hydrate.return_value = True
    mock_load_board.return_value = board
    mock_public_view.return_value = {
        "status": "AVAILABLE",
        "staking_policy": "PASS",
        "run_id": "board-1",
    }

    response = predictions(_request("predictions"))
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["status"] == "AVAILABLE"
    assert body["staking_policy"] == "PASS"
    assert body["production_fetch"] == "/fetch/nfl"
    # The read-only surface must pass the hosted staleness threshold so the view can label
    # a stale board instead of serving it silently.
    mock_public_view.assert_called_once_with(
        board, max_board_age_hours=get_settings().hosted_picks_max_observation_age_hours
    )


@patch("function_app.public_board_view")
@patch("function_app.load_latest_board")
@patch("function_app.hydrate_latest_board")
def test_api_nfl_returns_same_read_only_board_contract(
    mock_hydrate: MagicMock,
    mock_load_board: MagicMock,
    mock_public_view: MagicMock,
) -> None:
    board = {"run_id": "board-1"}
    mock_hydrate.return_value = True
    mock_load_board.return_value = board
    mock_public_view.return_value = {
        "status": "AVAILABLE",
        "staking_policy": "PASS",
        "run_id": "board-1",
    }

    response = nfl_api(_request("nfl"))
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body == {
        "production_fetch": "/fetch/nfl",
        "status": "AVAILABLE",
        "staking_policy": "PASS",
        "run_id": "board-1",
    }
    mock_hydrate.assert_called_once()
    mock_load_board.assert_called_once()
    mock_public_view.assert_called_once_with(
        board, max_board_age_hours=get_settings().hosted_picks_max_observation_age_hours
    )


def test_fetch_nfl_requires_odds_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)

    response = fetch_nfl(
        func.HttpRequest(method="POST", url="https://localhost/fetch/nfl", body=b"")
    )
    body = json.loads(response.get_body())

    assert response.status_code == 503
    assert body["ready"] is False
    assert body["staking_policy"] == "PASS"
    assert body["production_fetch"] == "/fetch/nfl"
    assert body["blockers"] == ["THE_ODDS_API_KEY is not configured"]


@patch("function_app.build_today_pick_card")
@patch("function_app.persist_data_dir")
@patch("function_app.run_prediction_board")
@patch("function_app.evaluate_readiness")
def test_fetch_nfl_runs_paid_capture_when_configured(
    mock_readiness: MagicMock,
    mock_board: MagicMock,
    mock_persist: MagicMock,
    mock_pick_card: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mock_readiness.return_value = _ready_report()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-only-key")
    mock_board.return_value = BoardRunResult(
        run_id="20260910T120000Z",
        model_version="test-model",
        season=2026,
        game_count=1,
        cell_count=15,
        quoted_cell_games=1,
        full_15_union_count=1,
        full_15_book_game_count=1,
        capture={"observed_count": 15},
        output_dir="data/predictions/model=test/run=20260910T120000Z",
        board_sha256="b" * 64,
    )
    mock_persist.return_value = 3
    mock_pick_card.return_value.payload = {
        **_CARD_BOARD_SOURCE,
        "ready": True,
        "staking_policy": "PASS",
        "official_bet_count": 0,
        "official_bets": [],
        "tracking_lean_count": 0,
        "tracking_leans": [],
        "pick_count": 0,
        "picks": [],
    }

    request = func.HttpRequest(
        method="POST",
        url="https://localhost/fetch/nfl?season=2026&capture_limit=1",
        params={"season": "2026", "capture_limit": "1"},
        body=b"",
    )
    response = fetch_nfl(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["schema_version"] == "nfl-fetch-v2"
    assert body["ready"] is True
    assert body["board_refresh_ready"] is True
    assert body["serving_status"] == "READY"
    assert body["staking_policy"] == "PASS"
    assert body["production_fetch"] == "/fetch/nfl"
    assert body["capture_limit"] == 1
    assert body["lookahead_hours"] == 120
    assert body["persisted_blob_count"] == 3
    assert body["capture"] == {"observed_count": 15}
    assert body["pick_card"]["ready"] is True
    assert body["pick_card_ready"] is True
    assert body["official_bet_count"] == 0
    assert body["official_bets"] == []
    assert body["tracking_lean_count"] == 0
    assert body["tracking_leans"] == []
    assert body["pick_card"]["pick_count"] == 0
    assert body["pick_count"] == 0
    assert body["picks"] == []
    mock_board.assert_called_once()
    assert mock_board.call_args.args[1] == 2026
    assert mock_board.call_args.kwargs["capture_limit"] == 1
    mock_pick_card.assert_called_once()
    mock_persist.assert_called_once()


@patch("function_app.build_today_pick_card")
@patch("function_app.persist_data_dir")
@patch("function_app.run_prediction_board")
@patch("function_app.evaluate_readiness")
def test_fetch_nfl_uses_unlock_staking_when_configured(
    mock_readiness: MagicMock,
    mock_board: MagicMock,
    mock_persist: MagicMock,
    mock_pick_card: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mock_readiness.return_value = _ready_report()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-only-key")
    monkeypatch.setenv("GBSV_NFL_UNLOCK_STAKING", "true")
    mock_board.return_value = BoardRunResult(
        run_id="20260910T120000Z",
        model_version="test-model",
        season=2026,
        game_count=1,
        cell_count=15,
        quoted_cell_games=1,
        full_15_union_count=1,
        full_15_book_game_count=1,
        capture={"observed_count": 15},
        output_dir="data/predictions/model=test/run=20260910T120000Z",
        board_sha256="b" * 64,
    )
    mock_persist.return_value = 3
    mock_pick_card.return_value.payload = {
        **_CARD_BOARD_SOURCE,
        "ready": True,
        "staking_policy": "PASS",
        "staking_override_requested": True,
        "staking_override_status": "REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE",
        "official_bet_count": 0,
        "official_bets": [],
        "tracking_lean_count": 1,
        "tracking_leans": [{"decision": "LEAN"}],
        "pick_count": 1,
        "picks": [{"decision": "LEAN"}],
    }

    request = func.HttpRequest(
        method="POST",
        url="https://localhost/fetch/nfl?season=2026&capture_limit=1",
        params={"season": "2026", "capture_limit": "1"},
        body=b"",
    )
    response = fetch_nfl(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["staking_policy"] == "PASS"
    assert body["pick_card"]["staking_policy"] == "PASS"
    assert body["pick_card_ready"] is True
    assert body["official_bet_count"] == 0
    assert body["official_bets"] == []
    assert body["pick_card"]["pick_count"] == 1
    assert body["pick_count"] == 1
    assert body["picks"] == [{"decision": "LEAN"}]
    assert mock_board.call_args.kwargs["unlock_staking"] is True
    assert mock_pick_card.call_args.kwargs["unlock_staking"] is True
    mock_persist.assert_called_once()


@patch("function_app._picks_response")
def test_api_nfl_fetch_is_dashboard_safe_and_never_runs_paid_capture(
    mock_picks_response: MagicMock,
) -> None:
    mock_picks_response.return_value = func.HttpResponse(
        json.dumps({"ready": False, "staking_policy": "PASS", "picks": []}),
        status_code=200,
        mimetype="application/json",
    )
    request = func.HttpRequest(
        method="POST",
        url="https://localhost/api/nfl/fetch?season=2026&lookahead_hours=120",
        params={"season": "2026", "lookahead_hours": "120"},
        body=b"",
    )

    response = api_nfl_fetch(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body == {"ready": False, "staking_policy": "PASS", "picks": []}
    mock_picks_response.assert_called_once_with(request, dashboard_safe=True)


@patch("function_app._picks_response")
def test_nfl_model_diagnostics_reuses_safe_card_and_filters_game(
    mock_picks_response: MagicMock,
) -> None:
    mock_picks_response.return_value = func.HttpResponse(
        json.dumps(
            {
                "ready": True,
                "ready_semantics": "card_published",
                "serving_status": "DEGRADED_RESEARCH_ONLY",
                "staking_policy": "PASS",
                "generated_at_utc": "2026-10-05T19:30:00+00:00",
                "model_version": "model-v1",
                "run_id": "pipeline-2026-10-05",
                "warnings": ["quotes unavailable"],
                "staking_blockers": ["PASS only"],
                "model_diagnostics": {
                    "schema_version": "nfl-model-diagnostics-v1",
                    "games": [
                        {"game_id": "game-1", "cells": [{"segment": "FG"}]},
                        {"game_id": "game-2", "cells": [{"segment": "1H"}]},
                    ],
                },
            }
        ),
        status_code=200,
        mimetype="application/json",
    )
    request = func.HttpRequest(
        method="GET",
        url="https://localhost/api/nfl/diagnostics?game_id=game-2",
        params={"game_id": "game-2"},
        body=b"",
    )

    response = nfl_model_diagnostics(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["schema_version"] == "nfl-diagnostics-response-v1"
    assert body["ready"] is True
    assert body["staking_policy"] == "PASS"
    assert body["diagnostics_available"] is True
    assert body["model_diagnostics"]["schema_version"] == "nfl-model-diagnostics-v1"
    assert body["model_diagnostics"]["games"] == [
        {"game_id": "game-2", "cells": [{"segment": "1H"}]}
    ]
    mock_picks_response.assert_called_once_with(request, dashboard_safe=True)


@patch("function_app._picks_response")
def test_nfl_model_diagnostics_reports_unavailable_without_capture(
    mock_picks_response: MagicMock,
) -> None:
    mock_picks_response.return_value = func.HttpResponse(
        json.dumps(
            {
                "ready": True,
                "staking_policy": "PASS",
                "warnings": ["published card is legacy"],
            }
        ),
        status_code=200,
        mimetype="application/json",
    )
    request = func.HttpRequest(
        method="GET",
        url="https://localhost/api/nfl/diagnostics",
        body=b"",
    )

    response = nfl_model_diagnostics(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["ready"] is True
    assert body["staking_policy"] == "PASS"
    assert body["diagnostics_available"] is False
    assert body["model_diagnostics"] is None
    mock_picks_response.assert_called_once_with(request, dashboard_safe=True)


@patch("function_app._picks_response")
def test_nfl_model_diagnostics_returns_not_found_for_unknown_game(
    mock_picks_response: MagicMock,
) -> None:
    mock_picks_response.return_value = func.HttpResponse(
        json.dumps(
            {
                "ready": True,
                "staking_policy": "PASS",
                "model_diagnostics": {"games": [{"game_id": "game-1"}]},
            }
        ),
        status_code=200,
        mimetype="application/json",
    )
    request = func.HttpRequest(
        method="GET",
        url="https://localhost/api/nfl/diagnostics?game_id=missing-game",
        params={"game_id": "missing-game"},
        body=b"",
    )

    response = nfl_model_diagnostics(request)
    body = json.loads(response.get_body())

    assert response.status_code == 404
    assert body["staking_policy"] == "PASS"
    assert body["game_id"] == "missing-game"
    mock_picks_response.assert_called_once_with(request, dashboard_safe=True)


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
    mock_hydrate: MagicMock, mock_readiness: MagicMock, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    mock_readiness.return_value = _ready_report()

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


@patch("function_app.open_container")
def test_upload_data_artifact_allows_strict_pipeline_manifest(
    mock_open_container: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GBSV_NFL_ENABLE_DATA_UPLOAD", "true")
    container = MagicMock()
    mock_open_container.return_value = container
    blob_name = "pipeline/2026-09-21/pipeline_run.json"
    request = func.HttpRequest(
        method="POST",
        url=f"https://localhost/data/upload?blob_name={blob_name}",
        params={"blob_name": blob_name},
        body=b"{}",
    )

    response = upload_data_artifact(request)

    assert response.status_code == 200
    container.upload_blob.assert_called_once_with(blob_name, b"{}")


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
    assert body["pick_count"] == 0
    assert body["picks"] == []
    assert body["blockers"] == ["test blocker"]


def test_nfl_picks_returns_dashboard_safe_payload_when_readiness_fails() -> None:
    row = _current_pick_row("LEAN")
    with (
        patch("function_app.evaluate_readiness") as mock_readiness,
        patch("function_app.build_today_pick_card") as mock_card,
    ):
        mock_readiness.return_value = ReadinessReport(
            ready=False,
            generated_at_utc="2026-09-09T12:00:00+00:00",
            quote_date_utc="2026-09-09",
            blockers=("test blocker",),
            evidence={},
        )
        mock_card.return_value.payload = {
            **_CARD_BOARD_SOURCE,
            "schema_version": "nfl-pick-card-v2",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "staking_policy": "PASS",
            "official_bet_count": 0,
            "official_bets": [],
            "tracking_lean_count": 1,
            "tracking_leans": [row],
            "pick_count": 1,
            "picks": [row],
            "games": [row],
        }
        request = func.HttpRequest(
            method="GET",
            url="https://localhost/api/nfl/picks?season=2026",
            params={"season": "2026"},
            body=b"",
        )

        response = nfl_picks(request)
        body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["ready"] is True
    assert body["ready_semantics"] == "card_published"
    assert body["staking_ready"] is False
    assert body["serving_status"] == "DEGRADED_RESEARCH_ONLY"
    assert body["staking_policy"] == "PASS"
    assert body["pick_count"] == 1
    assert body["picks"][0]["decision"] == "LEAN"
    assert body["picks"][0]["serving_eligible"] is True
    assert body["official_bets"] == []
    assert body["staking_blockers"] == ["test blocker"]
    assert "blockers" not in body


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
        evidence=dict(_READY_BOARD_EVIDENCE),
    )
    mock_card.return_value.payload = {
        **_CARD_BOARD_SOURCE,
        "staking_policy": "PASS",
        "official_bet_count": 0,
        "pick_count": 0,
        "picks": [],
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
    assert body["pick_count"] == 0
    assert body["picks"] == []
    mock_hydrate.assert_called_once()
    mock_card.assert_called_once()


@patch("function_app.build_today_pick_card")
@patch("function_app.evaluate_readiness")
@patch("function_app.hydrate_data_dir")
def test_nfl_picks_returns_dashboard_safe_research_card(
    mock_hydrate: MagicMock,
    mock_readiness: MagicMock,
    mock_card: MagicMock,
) -> None:
    mock_readiness.return_value = ReadinessReport(
        ready=True,
        generated_at_utc="2026-09-09T12:00:00+00:00",
        quote_date_utc="2026-09-09",
        blockers=(),
        evidence=dict(_READY_BOARD_EVIDENCE),
    )
    mock_card.return_value.payload = {
        **_CARD_BOARD_SOURCE,
        "staking_policy": "PASS",
        "official_bet_count": 0,
        "pick_count": 0,
        "picks": [],
        "tracking_leans": [],
        "games": [],
    }
    request = func.HttpRequest(
        method="GET",
        url="https://localhost/api/nfl/picks?season=2026&lookahead_hours=24",
        params={"season": "2026", "lookahead_hours": "24"},
        body=b"",
    )

    response = nfl_picks(request)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["ready"] is True
    assert body["staking_policy"] == "PASS"
    assert body["pick_count"] == 0
    assert body["picks"] == []
    mock_hydrate.assert_called_once()
    mock_card.assert_called_once()


@patch("function_app.build_today_pick_card")
@patch("function_app.evaluate_readiness")
@patch("function_app.hydrate_data_dir")
def test_picks_today_unlock_staking_propagates_to_builder(
    mock_hydrate: MagicMock,
    mock_readiness: MagicMock,
    mock_card: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _current_pick_row("BET")
    monkeypatch.setenv("GBSV_NFL_UNLOCK_STAKING", "true")
    mock_readiness.return_value = ReadinessReport(
        ready=True,
        generated_at_utc="2026-09-09T12:00:00+00:00",
        quote_date_utc="2026-09-09",
        blockers=(),
        evidence=dict(_READY_BOARD_EVIDENCE),
    )
    mock_card.return_value.payload = {
        **_CARD_BOARD_SOURCE,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "staking_policy": "ACTIVE",
        "official_bet_count": 1,
        "official_bets": [row],
        "pick_count": 1,
        "picks": [row],
        "tracking_leans": [],
        "games": [row],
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
    assert body["staking_policy"] == "ACTIVE"
    assert body["official_bet_count"] == 1
    assert body["pick_count"] == 1
    assert body["picks"][0]["decision"] == "BET"
    assert mock_card.call_args.kwargs["unlock_staking"] is True
    mock_hydrate.assert_called_once()


def test_dashboard_picks_response_is_cached_single_flight() -> None:
    import function_app as fa

    fa._picks_cache.clear()
    request = func.HttpRequest(method="GET", url="/api/api/nfl/fetch", body=b"", params={})
    calls: list[int] = []

    def fake(req: func.HttpRequest, *, dashboard_safe: bool) -> func.HttpResponse:
        calls.append(1)
        return func.HttpResponse(body=b"{}", status_code=200, mimetype="application/json")

    with patch("function_app._picks_response_uncached", side_effect=fake):
        first = fa._picks_response(request, dashboard_safe=True)
        second = fa._picks_response(request, dashboard_safe=True)
    first_body, second_body = json.loads(first.get_body()), json.loads(second.get_body())
    assert first_body.pop("served_at_utc") <= second_body.pop("served_at_utc")
    assert first_body == second_body
    assert first_body["pick_count"] == 0
    assert len(calls) == 1
    fa._picks_cache.clear()


def test_nfl_picks_ready_path_keeps_staking_pass_and_dashboard_fields() -> None:
    row = _current_pick_row("LEAN")
    with (
        patch("function_app.evaluate_readiness") as mock_readiness,
        patch("function_app.build_today_pick_card") as mock_card,
    ):
        mock_readiness.return_value = ReadinessReport(
            ready=True,
            generated_at_utc="2026-09-09T12:00:00+00:00",
            quote_date_utc="2026-09-09",
            blockers=(),
            evidence=dict(_READY_BOARD_EVIDENCE),
        )
        mock_card.return_value.payload = {
            **_CARD_BOARD_SOURCE,
            "schema_version": "nfl-pick-card-v2",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "staking_policy": "PASS",
            "official_bet_count": 0,
            "official_bets": [],
            "tracking_lean_count": 1,
            "tracking_leans": [row],
            "pick_count": 1,
            "picks": [row],
            "games": [row],
        }
        request = func.HttpRequest(
            method="GET",
            url="https://localhost/api/nfl/picks?season=2026&ready_path=1",
            params={"season": "2026", "ready_path": "1"},
            body=b"",
        )

        response = nfl_picks(request)
        body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["ready"] is True
    assert body["serving_status"] == "READY"
    assert body["staking_ready"] is False
    assert body["staking_policy"] == "PASS"
    assert body["official_bets"] == []
    assert body["official_bet_count"] == 0
    assert body["staking_blockers"] and "PASS" in body["staking_blockers"][0]
