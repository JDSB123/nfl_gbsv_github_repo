"""Store-backend selector wiring: default sqlite, safe fallbacks, dual-write semantics."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from gbsv_nfl.settings import Settings
from gbsv_nfl.storage import observation_store as factory_module
from gbsv_nfl.storage.observation_store import (
    DualWriteObservationStore,
    create_observation_store,
)
from gbsv_nfl.storage.observations import ObservationStore as SqliteObservationStore


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None, **overrides)


def test_default_backend_is_sqlite(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert settings.store_backend == "sqlite"
    store = create_observation_store(tmp_path, settings=settings)
    assert type(store) is SqliteObservationStore


def test_sqlite_backend_never_touches_sql(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sql_cls = MagicMock(side_effect=AssertionError("SQL must not be constructed"))
    monkeypatch.setattr(factory_module, "SqlObservationStore", sql_cls)
    store = create_observation_store(
        tmp_path,
        settings=_settings(tmp_path, sql_server_name="srv", sql_database_name="db"),
    )
    assert type(store) is SqliteObservationStore
    sql_cls.assert_not_called()


@pytest.mark.parametrize("backend", ["dual"])
def test_unconfigured_sql_falls_back_to_sqlite(tmp_path: Path, backend: str) -> None:
    store = create_observation_store(tmp_path, settings=_settings(tmp_path, store_backend=backend))
    assert type(store) is SqliteObservationStore


@pytest.mark.parametrize("read_only", [False, True])
def test_sql_backend_without_config_fails_closed(tmp_path: Path, read_only: bool) -> None:
    with pytest.raises(RuntimeError, match="SQL configuration is incomplete"):
        create_observation_store(
            tmp_path,
            settings=_settings(tmp_path, store_backend="sql"),
            read_only=read_only,
        )


@pytest.mark.parametrize("read_only", [False, True])
def test_sql_backend_schema_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
) -> None:
    sql = MagicMock()
    sql.initialize_schema.side_effect = RuntimeError("SQL unavailable")
    sqlite = MagicMock(side_effect=AssertionError("SQL must not fall back to SQLite"))
    monkeypatch.setattr(factory_module, "SqlObservationStore", MagicMock(return_value=sql))
    monkeypatch.setattr(factory_module, "SqliteObservationStore", sqlite)
    with pytest.raises(RuntimeError, match="SQL observation store initialization failed"):
        create_observation_store(
            tmp_path,
            settings=_settings(
                tmp_path, store_backend="sql", sql_server_name="srv", sql_database_name="db"
            ),
            read_only=read_only,
        )
    sql.close.assert_called_once()
    sqlite.assert_not_called()


def test_unknown_backend_falls_back_to_sqlite(tmp_path: Path) -> None:
    store = create_observation_store(tmp_path, settings=_settings(tmp_path, store_backend="nope"))
    assert type(store) is SqliteObservationStore


def test_schema_init_failure_falls_back_to_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sql = MagicMock()
    sql.initialize_schema.side_effect = RuntimeError("login failed")
    monkeypatch.setattr(factory_module, "SqlObservationStore", MagicMock(return_value=sql))
    store = create_observation_store(
        tmp_path,
        settings=_settings(
            tmp_path, store_backend="dual", sql_server_name="srv", sql_database_name="db"
        ),
    )
    assert type(store) is SqliteObservationStore


def test_dual_backend_builds_dual_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sql = MagicMock()
    monkeypatch.setattr(factory_module, "SqlObservationStore", MagicMock(return_value=sql))
    store = create_observation_store(
        tmp_path,
        settings=_settings(
            tmp_path, store_backend="DUAL", sql_server_name="srv", sql_database_name="db"
        ),
    )
    assert isinstance(store, DualWriteObservationStore)
    sql.initialize_schema.assert_called_once()


def test_dual_write_writes_both_and_reads_sqlite() -> None:
    sqlite, sql = MagicMock(), MagicMock()
    sqlite.persist_dropped.return_value = (0, 0)
    sql.persist_dropped.return_value = (0, 0)
    dual = DualWriteObservationStore(sqlite, sql)
    dual.persist_normalized([], [])
    sqlite.persist.assert_called_once()
    sql.persist.assert_called_once()
    now = datetime.now(UTC)
    dual.all()
    dual.between_utc(now, now)
    dual.for_provider_timestamp_date("2026-10-12")
    dual.dropped_quotes()
    sqlite.all.assert_called_once()
    sqlite.between_utc.assert_called_once()
    sqlite.for_provider_timestamp_date.assert_called_once()
    sqlite.dropped_quotes.assert_called_once()
    sql.all.assert_not_called()
    sql.between_utc.assert_not_called()


def test_dual_write_sql_failure_does_not_break_sqlite() -> None:
    sqlite, sql = MagicMock(), MagicMock()
    sql.persist.side_effect = RuntimeError("sql down")
    sql.persist_dropped.side_effect = RuntimeError("sql down")
    sqlite.persist_dropped.return_value = (1, 0)
    dual = DualWriteObservationStore(sqlite, sql)
    assert dual.persist([]) is sqlite.persist.return_value
    assert dual.persist_dropped([]) == (1, 0)


@pytest.mark.parametrize(
    "module_name",
    [
        "gbsv_nfl.ingestion.scheduled_odds",
        "gbsv_nfl.pipeline.timers",
        "gbsv_nfl.pipeline.board",
        "gbsv_nfl.pipeline.live",
        "gbsv_nfl.pipeline.model_pipeline",
        "gbsv_nfl.pipeline.post_game",
        "gbsv_nfl.evaluation.readiness_strict",
        "gbsv_nfl.cli",
    ],
)
def test_production_paths_use_selector(module_name: str) -> None:
    module = __import__(module_name, fromlist=["_"])
    source = inspect.getsource(module)
    assert "create_observation_store(" in source
    assert "ObservationStore(settings" not in source


def test_read_only_dual_skips_sql(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sql_cls = MagicMock(side_effect=AssertionError("SQL must not be constructed"))
    monkeypatch.setattr(factory_module, "SqlObservationStore", sql_cls)
    store = create_observation_store(
        tmp_path,
        settings=_settings(
            tmp_path, store_backend="dual", sql_server_name="srv", sql_database_name="db"
        ),
        read_only=True,
    )
    assert type(store) is SqliteObservationStore
    sql_cls.assert_not_called()
