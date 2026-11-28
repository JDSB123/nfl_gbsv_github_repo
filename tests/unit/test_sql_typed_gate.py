"""The reduced board read must not depend on a table-wide NULL scan (2026-10-21 hang)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.storage.sql_observations import SqlObservationStore


class _Cursor:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self._rows: list[Any] = []

    def execute(self, sql: str, params: Any = ()) -> _Cursor:
        self.log.append(sql)
        if "COL_LENGTH('odds_observations', 'game_id')" in sql:
            self._rows = [(36,)]
        elif sql.startswith("SELECT CASE WHEN COL_LENGTH"):
            self._rows = [(1,)]
        else:
            self._rows = []
        return self

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Conn:
    def __init__(self) -> None:
        self.log: list[str] = []
        self.commits = 0

    def cursor(self) -> _Cursor:
        return _Cursor(self.log)

    def commit(self) -> None:
        self.commits += 1


def _store(conn: _Conn) -> SqlObservationStore:
    store = SqlObservationStore(server="test-only.invalid", database="test-only")
    store._connection = conn
    return store


def test_typed_gate_has_no_table_wide_null_scan() -> None:
    conn = _Conn()
    now = datetime.now(UTC)
    list(
        _store(conn).iter_between_utc(
            now - timedelta(days=2), now, game_ids=["g1", "g2"], latest_timestamps_per_key=2
        )
    )
    gate = [s for s in conn.log if s.startswith("SELECT CASE WHEN COL_LENGTH")]
    assert gate and "quote_ts IS NULL" not in gate[0]
    assert not any("NOT EXISTS (SELECT 1 FROM odds_observations" in s for s in conn.log)


def test_reduced_read_fills_only_the_board_games_then_ranks() -> None:
    conn = _Conn()
    now = datetime.now(UTC)
    list(
        _store(conn).iter_between_utc(
            now - timedelta(days=2), now, game_ids=["g2", "g1"], latest_timestamps_per_key=2
        )
    )
    fills = [i for i, s in enumerate(conn.log) if s.startswith("UPDATE odds_observations")]
    ranks = [i for i, s in enumerate(conn.log) if "DENSE_RANK()" in s]
    assert len(fills) == 1 and ranks and fills[0] < ranks[0]
    assert "WHERE game_id IN (?,?) AND quote_ts IS NULL" in conn.log[fills[0]]
    assert conn.commits >= 1


def test_fill_failure_does_not_block_the_read() -> None:
    conn = _Conn()
    store = _store(conn)

    class _Boom(_Cursor):
        def execute(self, sql: str, params: Any = ()) -> _Cursor:
            if sql.startswith("UPDATE"):
                raise RuntimeError("test-only failure")
            return super().execute(sql, params)

    conn.cursor = lambda: _Boom(conn.log)  # type: ignore[method-assign]
    now = datetime.now(UTC)
    rows = list(
        store.iter_between_utc(
            now - timedelta(days=1), now, game_ids=["g1"], latest_timestamps_per_key=2
        )
    )
    assert rows == []
    assert any("DENSE_RANK()" in s for s in conn.log)
