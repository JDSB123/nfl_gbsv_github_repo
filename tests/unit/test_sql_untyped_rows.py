"""Rows whose typed columns are NULL must not vanish from board/card reads (2026-10-22).

The ranked read filters on ``quote_ts``; a freshly inserted row whose best-effort typed
fill failed (or raced a writer) was invisible, so the card reported "two-sided market
quote is missing" while the board still showed older lines for the same game.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.storage.sql_observations import SqlObservationStore, typed_values

NOW = datetime(2026, 10, 22, 22, 10, tzinfo=UTC)


def _obs(i: str, game: str, minutes_ago: int) -> OddsObservation:
    ts = NOW - timedelta(minutes=minutes_ago)
    return OddsObservation(
        observation_id=i,
        game_id=game,
        provider="the_odds_api",
        provider_event_id="e",
        bookmaker="draftkings",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side="CHI",
        line=-3.0,
        american_price=-110,
        decimal_price=1.909,
        implied_probability_raw=0.524,
        provider_timestamp_utc=ts,
        ingested_at_utc=ts,
        is_live=False,
        raw_payload_ref="r",
    )


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn
        self._rows: list[Any] = []
        self.rowcount = 1

    def execute(self, sql: str, params: Any = ()) -> _Cursor:
        self.conn.log.append((sql, params))
        if "COL_LENGTH('odds_observations', 'game_id')" in sql:
            self._rows = [(36,)]
        elif "COL_LENGTH('odds_observations', 'quote_ts')" in sql and "CASE" not in sql:
            self._rows = [(8,)]
        elif sql.startswith("SELECT CASE WHEN COL_LENGTH"):
            self._rows = [(1,)]
        elif "DENSE_RANK()" in sql:
            self._rows = [(o.model_dump_json(),) for o in self.conn.ranked]
        elif "quote_ts IS NULL ORDER BY observation_id" in sql:
            self._rows = [(o.model_dump_json(),) for o in self.conn.untyped]
        else:
            self._rows = []
        return self

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Conn:
    def __init__(self, ranked: list[OddsObservation], untyped: list[OddsObservation]) -> None:
        self.log: list[tuple[str, Any]] = []
        self.ranked, self.untyped = ranked, untyped

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


def _store(conn: _Conn) -> SqlObservationStore:
    store = SqlObservationStore(server="test-only.invalid", database="test-only")
    store._connection = conn
    return store


def test_untyped_fresh_rows_are_returned_by_the_reduced_read() -> None:
    old = _obs("old", "g1", 600)  # typed, outside an 8h card window
    fresh = _obs("fresh", "g1", 11)  # quote_ts NULL: invisible to the rank
    conn = _Conn(ranked=[], untyped=[fresh])
    rows = list(
        _store(conn).iter_between_utc(
            NOW - timedelta(hours=8), NOW, game_ids=["g1"], latest_timestamps_per_key=1
        )
    )
    assert [o.observation_id for o in rows] == ["fresh"]
    conn2 = _Conn(ranked=[old], untyped=[fresh])
    rows2 = list(
        _store(conn2).iter_between_utc(
            NOW - timedelta(days=45), NOW, game_ids=["g1"], latest_timestamps_per_key=2
        )
    )
    assert {o.observation_id for o in rows2} == {"old", "fresh"}


def test_untyped_rows_outside_window_or_live_are_dropped() -> None:
    stale = _obs("stale", "g1", 60 * 24 * 3)
    conn = _Conn(ranked=[], untyped=[stale])
    rows = list(
        _store(conn).iter_between_utc(
            NOW - timedelta(hours=8), NOW, game_ids=["g1"], latest_timestamps_per_key=1
        )
    )
    assert rows == []


def test_order_by_game_keeps_each_game_contiguous() -> None:
    a1, b1 = _obs("a1", "ga", 30), _obs("b1", "gb", 30)
    a_untyped = _obs("a2", "ga", 5)
    conn = _Conn(ranked=[a1, b1], untyped=[a_untyped])
    rows = list(
        _store(conn).iter_between_utc(
            NOW - timedelta(hours=8),
            NOW,
            game_ids=["ga", "gb"],
            latest_timestamps_per_key=1,
            order_by_game=True,
        )
    )
    games = [o.game_id for o in rows]
    assert games == ["ga", "ga", "gb"]


def test_persist_writes_typed_columns_in_the_insert() -> None:
    conn = _Conn(ranked=[], untyped=[])
    obs = _obs("new", "g1", 1)
    _store(conn).persist([obs])
    merges = [(s, p) for s, p in conn.log if s.strip().startswith("MERGE INTO odds_observations")]
    assert len(merges) == 1
    sql, params = merges[0]
    assert "quote_ts" in sql and "bookmaker" in sql
    assert tuple(params[3:]) == typed_values(obs)
    assert params[-1] == json.loads(obs.model_dump_json())["provider_timestamp_utc"]
    assert params[-2] == "false"
