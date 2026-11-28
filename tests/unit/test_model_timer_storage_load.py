from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from gbsv_nfl.pipeline import timers
from gbsv_nfl.storage.obs_cache import CACHE_PREFIX, GameObservationCache


class _Container:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.gets: list[str] = []

    def list_blobs(self) -> Any:
        return iter(self.names)

    def download_blob(self, name: str) -> bytes | None:
        self.gets.append(name)
        return None


def test_cache_miss_issues_no_get() -> None:
    container = _Container([f"{CACHE_PREFIX}a.jsonl.gz", "other/x"])
    cache = GameObservationCache(container)  # type: ignore[arg-type]
    assert cache.get("b") is None
    assert cache.get("c") is None
    assert container.gets == []
    cache.get("a")
    assert container.gets == [f"{CACHE_PREFIX}a.jsonl.gz"]


def test_sql_backend_skips_sqlite_hydrate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def _fake(d: object) -> bool:
        calls.append(d)
        return True

    monkeypatch.setattr(timers, "hydrate_live_observation_store", _fake)
    sql = SimpleNamespace(store_backend="sql", gbsv_nfl_data_dir="/tmp/x")
    assert timers._hydrate_live_odds_if_needed(sql) is False  # type: ignore[arg-type]
    assert calls == []
    lite = SimpleNamespace(store_backend="sqlite", gbsv_nfl_data_dir="/tmp/x")
    assert timers._hydrate_live_odds_if_needed(lite) is True  # type: ignore[arg-type]
    assert calls == ["/tmp/x"]
