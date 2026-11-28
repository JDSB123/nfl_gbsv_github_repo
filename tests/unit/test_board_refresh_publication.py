"""The deployment refresh must publish the exact board while holding the writer lease."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import function_app
from gbsv_nfl.concurrency.locks import LockAcquisitionError, lock_blob_name
from gbsv_nfl.pipeline.board import _payload_hash
from gbsv_nfl.settings import Settings


@pytest.fixture
def refresh_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    # Synthetic board bytes are test-only and exercise the real hash/publication path.
    payload = {"run_id": "test-review-refresh", "games": [], "staking_policy": "PASS"}
    digest = _payload_hash(payload)
    payload["board_sha256"] = digest
    latest = tmp_path / "predictions" / "latest.json"
    latest.parent.mkdir()
    latest.write_text(json.dumps(payload))
    result = SimpleNamespace(run_id=payload["run_id"], board_sha256=digest, game_count=0)
    compute = MagicMock(return_value=result)
    lock = MagicMock()
    lock_factory = MagicMock(return_value=lock)
    container = MagicMock()
    persist = MagicMock(return_value=0)
    hydrate = MagicMock(return_value=True)
    monkeypatch.setattr("gbsv_nfl.pipeline.board.run_prediction_board", compute)
    monkeypatch.setattr("gbsv_nfl.concurrency.locks.DistributedLock", lock_factory)
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.persist_data_dir", persist)
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.hydrate_live_observation_store", hydrate)
    return SimpleNamespace(
        settings=Settings(gbsv_nfl_data_dir=tmp_path, store_backend="sql"),
        container=container,
        compute=compute,
        lock=lock,
        lock_factory=lock_factory,
        persist=persist,
        hydrate=hydrate,
        latest=latest,
    )


def test_board_refresh_confirms_storage_ack_even_when_sync_has_no_changes(
    refresh_context: SimpleNamespace,
) -> None:
    ctx = refresh_context
    response = function_app._run_board_only_refresh(ctx.settings, 2026, ctx.container)
    body = json.loads(response.get_body())
    assert response.status_code == 200
    assert body["publication"] == "published"
    assert body["persisted_blob_count"] == 1
    assert body["staking_policy"] == "PASS"
    assert ctx.compute.call_args.kwargs["capture_limit"] == 0
    ctx.hydrate.assert_not_called()
    ctx.container.get_blob_client.assert_called_once_with(lock_blob_name("model-pipeline"))
    ctx.container.upload_blob.assert_called_once_with(
        "predictions/latest.json", ctx.latest.read_bytes()
    )
    ctx.lock.release.assert_called_once()


def test_board_refresh_does_not_compute_when_another_writer_holds_lease(
    refresh_context: SimpleNamespace,
) -> None:
    ctx = refresh_context
    ctx.lock.acquire.side_effect = LockAcquisitionError("test contention")
    response = function_app._run_board_only_refresh(ctx.settings, 2026, ctx.container)
    assert response.status_code == 409
    ctx.compute.assert_not_called()
    ctx.container.upload_blob.assert_not_called()
    ctx.lock.release.assert_not_called()


@pytest.mark.parametrize("failure", ["sync", "upload", "wrong_board", "changed_during_sync"])
def test_board_refresh_never_reports_success_without_exact_published_board(
    refresh_context: SimpleNamespace, failure: str
) -> None:
    ctx = refresh_context
    if failure == "sync":
        ctx.persist.side_effect = RuntimeError("test storage failure")
    elif failure == "upload":
        ctx.container.upload_blob.side_effect = RuntimeError("test upload failure")
    elif failure == "wrong_board":
        ctx.latest.write_text('{"run_id":"other-test-run","board_sha256":"wrong"}')
    else:
        def replace_board(*args: object) -> int:
            ctx.latest.write_text('{"run_id":"concurrent-test-run"}')
            return 1

        ctx.persist.side_effect = replace_board
    response = function_app._run_board_only_refresh(ctx.settings, 2026, ctx.container)
    body = json.loads(response.get_body())
    assert response.status_code == 503
    assert "publication" not in body
    ctx.lock.release.assert_called_once()


def test_board_refresh_requires_odds_hydration_for_sqlite(
    refresh_context: SimpleNamespace,
) -> None:
    ctx = refresh_context
    ctx.settings.store_backend = "sqlite"
    ctx.hydrate.return_value = False
    response = function_app._run_board_only_refresh(ctx.settings, 2026, ctx.container)
    assert response.status_code == 503
    ctx.compute.assert_not_called()
    ctx.container.upload_blob.assert_not_called()
    ctx.lock.release.assert_called_once()
