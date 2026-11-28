"""Weather snapshot carry-forward, single-owner snapshot lease, readiness index path."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from gbsv_nfl.domain.models import WeatherObservation
from gbsv_nfl.evaluation.readiness_observations import collect_readiness_observations
from gbsv_nfl.pipeline.forecast_weather import SNAPSHOT_NAME, _Obs, load_snapshot, write_snapshot
from gbsv_nfl.storage.sql_observations import SqlObservationStore
from gbsv_nfl.storage.weather import WeatherStore

NOW = datetime(2026, 11, 16, 2, 7, tzinfo=UTC)
NOV22 = datetime(2026, 11, 22, 18, tzinfo=UTC)
NOV24 = datetime(2026, 11, 24, 1, tzinfo=UTC)


def _obs(venue: str, when: datetime, ingested: datetime, temp: float) -> _Obs:
    return _Obs(venue, when, ingested, temp, 5.0)


def _rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    data = json.loads(path.read_text())
    return {(r["venue_id"], r["observed_at_utc"]): r for r in data["observations"]}


def test_partial_worker_snapshot_keeps_other_workers_forecasts(tmp_path: Path) -> None:
    # 2026-11-16: the 00:07Z worker captured the Nov 22 venues; the 02:00Z worker
    # only fetched WAS and its snapshot overwrote the day's blob, erasing them.
    earlier = [_obs("buf", NOV22, NOW - timedelta(hours=2), 41.0)]
    WeatherStore(tmp_path).persist(
        (
            WeatherObservation(
                venue_id="was", observed_at_utc=NOV24, ingested_at_utc=NOW, temp=46.0,
                wind=7.0, precip=None, conditions=None, source_ref="raw/vc",
            ),
        ),
        ingested_at_utc=NOW,
    )
    out = tmp_path / "pipeline" / "2026-11-16"
    path = write_snapshot(tmp_path, out, NOW, earlier)
    assert path is not None
    rows = _rows(path)
    assert set(rows) == {("buf", NOV22.isoformat()), ("was", NOV24.isoformat())}
    # The hosted wrapper rewrites the same path after the run: nothing is lost.
    rows_again = _rows(write_snapshot(tmp_path, out, NOW) or path)
    assert rows_again == rows
    loaded = load_snapshot(tmp_path, NOW)
    assert {o.venue_id for o in loaded} == {"buf", "was"}


def test_snapshot_merge_keeps_newest_ingestion_and_drops_future_or_past(tmp_path: Path) -> None:
    out = tmp_path / "pipeline" / "2026-11-16"
    carry = [
        _obs("buf", NOV22, NOW - timedelta(hours=3), 40.0),
        _obs("buf", NOV22, NOW - timedelta(hours=1), 42.0),
        _obs("chi", NOW - timedelta(hours=12), NOW - timedelta(hours=13), 30.0),  # past
        _obs("den", NOV22, NOW + timedelta(minutes=5), 50.0),  # not yet available
    ]
    path = write_snapshot(tmp_path, out, NOW, carry)
    assert path is not None
    rows = _rows(path)
    assert list(rows) == [("buf", NOV22.isoformat())]
    assert rows[("buf", NOV22.isoformat())]["temp"] == 42.0


def test_no_sources_writes_nothing(tmp_path: Path) -> None:
    assert write_snapshot(tmp_path, tmp_path / "pipeline" / "d", NOW) is None
    assert not (tmp_path / "pipeline" / "d" / SNAPSHOT_NAME).exists()


# ---------------------------------------------------------------- snapshot lease


class _Lock:
    def __init__(self) -> None:
        self.released = False

    def release(self) -> None:
        self.released = True


def _boards(*stamps: str) -> MagicMock:
    container = MagicMock()
    container.download_blob.side_effect = [
        json.dumps({"generated_at_utc": stamp}).encode() for stamp in stamps
    ]
    return container


def test_held_lease_defers_to_owner_without_rebuilding(monkeypatch: Any) -> None:
    import function_app as fa

    built: list[int] = []
    monkeypatch.setattr(fa, "open_container", lambda: MagicMock())
    monkeypatch.setattr(fa, "_acquire_picks_snapshot_lease", lambda c: ("held", None))
    def build(settings: Any) -> dict[str, Any]:
        built.append(1)
        return {}

    monkeypatch.setattr(fa, "_rebuild_picks_snapshots_locked", build)
    result = fa._rebuild_picks_snapshots(MagicMock(), trigger="board_refresh")
    assert result == {"deferred_to_lease_owner": True, "trigger": "board_refresh"}
    assert built == []


def test_owner_rebuilds_again_when_board_published_meanwhile(monkeypatch: Any) -> None:
    import function_app as fa

    lock = _Lock()
    calls: list[int] = []
    container = _boards("2026-11-16T02:00:00+00:00", "2026-11-16T03:00:38+00:00")
    monkeypatch.setattr(fa, "open_container", lambda: container)
    monkeypatch.setattr(fa, "_acquire_picks_snapshot_lease", lambda c: ("acquired", lock))

    def build(settings: Any) -> dict[str, Any]:
        calls.append(1)
        return {"elapsed_s": 10.0 * len(calls)}

    monkeypatch.setattr(fa, "_rebuild_picks_snapshots_locked", build)
    result = fa._rebuild_picks_snapshots(MagicMock())
    assert len(calls) == 2
    assert result["board_generated_at_utc"] == "2026-11-16T03:00:38+00:00"
    assert result["previous_elapsed_s"] == 10.0
    assert result["lease"] == "acquired"
    assert lock.released


def test_owner_builds_once_when_board_unchanged_and_releases_on_error(monkeypatch: Any) -> None:
    import function_app as fa

    lock = _Lock()
    stamp = "2026-11-16T03:00:38+00:00"
    monkeypatch.setattr(fa, "open_container", lambda: _boards(stamp, stamp))
    monkeypatch.setattr(fa, "_acquire_picks_snapshot_lease", lambda c: ("acquired", lock))
    calls: list[int] = []
    def build_once(settings: Any) -> dict[str, Any]:
        calls.append(1)
        return {"elapsed_s": 1.0}

    monkeypatch.setattr(fa, "_rebuild_picks_snapshots_locked", build_once)
    assert fa._rebuild_picks_snapshots(MagicMock())["board_generated_at_utc"] == stamp
    assert calls == [1] and lock.released

    lock2 = _Lock()
    monkeypatch.setattr(fa, "open_container", lambda: _boards(stamp, stamp))
    monkeypatch.setattr(fa, "_acquire_picks_snapshot_lease", lambda c: ("acquired", lock2))

    def boom(settings: Any) -> dict[str, Any]:
        raise RuntimeError("x")

    monkeypatch.setattr(fa, "_rebuild_picks_snapshots_locked", boom)
    with pytest.raises(RuntimeError):
        fa._rebuild_picks_snapshots(MagicMock())
    assert lock2.released


def test_lease_acquire_classifies_held_and_never_breaks(monkeypatch: Any) -> None:
    import function_app as fa
    from gbsv_nfl.concurrency import locks

    class Held:
        def __init__(self, *a: Any, **k: Any) -> None: ...

        def acquire(self, wait: bool = False) -> bool:
            raise locks.LockAcquisitionError("held")

    monkeypatch.setattr(locks, "DistributedLock", Held)
    assert fa._acquire_picks_snapshot_lease(MagicMock()) == ("held", None)
    assert fa._acquire_picks_snapshot_lease(None) == ("unavailable", None)


# ------------------------------------------------------------- readiness index

START = NOW - timedelta(hours=6)


def _sql_store(index_ready: bool) -> tuple[MagicMock, MagicMock]:
    store = MagicMock(spec=SqlObservationStore)
    store.READINESS_INDEX = SqlObservationStore.READINESS_INDEX
    store.readiness_index_ready.return_value = index_ready
    cursor = store._get_connection.return_value.cursor.return_value
    cursor.__iter__.return_value = iter([])
    return store, cursor


def test_readiness_uses_typed_index_seek_with_untyped_json_rows() -> None:
    store, cursor = _sql_store(True)
    collect_readiness_observations(store, START, NOW, provider="the_odds_api", date_str="d")
    query, params = cursor.execute.call_args.args
    assert "WITH (INDEX(IX_odds_observations_quote_ts))" in query
    assert "quote_ts IS NULL" in query  # rows not yet typed still read from JSON
    assert "UNION ALL" in query and "COUNT_BIG(*)" in query
    assert all(t not in query.upper() for t in ("TOP ", "DENSE_RANK", "UPDATE ", "DELETE "))
    assert tuple(params) == (
        START.isoformat(), NOW.isoformat(),
        START.date().isoformat(), NOW.date().isoformat(),
        START.isoformat(), NOW.isoformat(),
    )


def test_typed_readiness_failure_falls_back_to_canonical_json() -> None:
    store, cursor = _sql_store(True)
    calls: list[str] = []

    def execute(sql: str, *params: Any) -> None:
        calls.append(sql)
        if len(calls) == 1:
            raise RuntimeError("plan failure")

    cursor.execute.side_effect = execute
    collect_readiness_observations(store, START, NOW, provider="the_odds_api", date_str="d")
    assert "IX_odds_observations_quote_ts" in calls[0]
    assert "IX_odds_observations_quote_ts" not in calls[1]
    assert "provider_timestamp_date >= ?" in calls[1]


class _Conn:
    def __init__(self, states: list[str]) -> None:
        self.autocommit = False
        self.states = states
        self.ddl: list[tuple[str, bool]] = []
        self.resume_error = "The operation has been paused by MAX_DURATION"
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def cursor(self) -> _Conn:
        return self

    def execute(self, sql: str, params: Any = ()) -> _Conn:
        self._sql = sql
        if sql.startswith(("CREATE INDEX", "ALTER INDEX")):
            self.ddl.append((sql, self.autocommit))
            self.states.pop(0)
            if "RESUME" in sql:
                raise RuntimeError(self.resume_error)
        return self

    def fetchone(self) -> Any:
        if "COL_LENGTH" in self._sql:
            return (16,)
        state = self.states[0]
        if "index_resumable_operations" in self._sql:
            if "percent_complete FROM" in self._sql and "state_desc" not in self._sql:
                return (42.0,) if state in {"paused", "running"} else None
            return (state.upper(), 42.0) if state in {"paused", "running"} else None
        return (1,) if state == "ready" else None


@pytest.mark.parametrize(
    ("states", "verb", "ready"),
    [(["missing", "ready"], "CREATE INDEX", True), (["paused", "paused"], "ALTER INDEX", False)],
)
def test_readiness_index_step_is_resumable_outside_transactions(
    states: list[str], verb: str, ready: bool
) -> None:
    store = SqlObservationStore(server="s", database="d")
    conn = _Conn(states)
    store._connection = conn
    result = store.readiness_index_step(max_minutes=3)
    (sql, autocommit), = conn.ddl
    assert sql.startswith(verb) and "MAX_DURATION = 3 MINUTES" in sql
    if verb == "CREATE INDEX":
        assert "RESUMABLE = ON" in sql and "ONLINE = ON" in sql
        assert "INCLUDE (bookmaker, segment, market)" in sql
    assert autocommit is True and conn.autocommit is False
    assert result["index_ready"] is ready


def test_readiness_index_step_is_idempotent_when_ready() -> None:
    store = SqlObservationStore(server="s", database="d")
    conn = _Conn(["ready"])
    store._connection = conn
    assert store.readiness_index_step()["index_ready"] is True
    assert conn.ddl == []


def test_readiness_index_slice_tolerates_session_drop_at_max_duration() -> None:
    # Live 2026-11-16: each 3-min slice ended with 08S01 TCP 104 on the session.
    store = SqlObservationStore(server="s", database="d")
    conn = _Conn(["paused", "paused"])
    conn.resume_error = "('08S01', '[08S01] TCP Provider: Error code 0x68 (104)')"
    store._connection = conn
    reconnects: list[int] = []

    def reconnect() -> _Conn:
        reconnects.append(1)
        store._connection = conn
        return conn

    store._get_connection = reconnect  # type: ignore[method-assign]
    result = store.readiness_index_step(max_minutes=3)
    assert conn.closed and result["paused_by_max_duration"] is True
    assert result["state"] == "paused" and result["index_ready"] is False
    assert reconnects  # reconnected after the dropped session


def test_readiness_index_slice_reraises_real_errors() -> None:
    store = SqlObservationStore(server="s", database="d")
    conn = _Conn(["paused", "paused"])
    conn.resume_error = "Msg 1105 could not allocate space"
    store._connection = conn
    with pytest.raises(RuntimeError, match="allocate"):
        store.readiness_index_step(max_minutes=3)
    assert conn.autocommit is False


# --------------------------------------------------------------- weather fill


class _Blobs:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def download_blob(self, name: str) -> bytes | None:
        return self.store.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.store[name] = data


def _record(game_id: str, kickoff: datetime, venue: str, roof: str = "outdoors") -> Any:
    from types import SimpleNamespace

    from gbsv_nfl.domain.models import GameStatus

    return SimpleNamespace(
        game=SimpleNamespace(
            game_id=game_id, status=GameStatus.SCHEDULED, scheduled_start_utc=kickoff
        ),
        venue_observation=SimpleNamespace(source_venue_id=venue, roof=roof),
    )


class _Fetch:
    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[tuple[float, float]] = []
        self.fail = fail

    def fetch_hourly(self, lat: float, lon: float, start: datetime, end: datetime) -> Any:
        self.calls.append((lat, lon))
        if self.fail:
            raise RuntimeError(self.fail)
        hours = [
            {"datetimeEpoch": int((start + timedelta(hours=h)).timestamp()), "temp": 40.0 + h,
             "windspeed": 9.0}
            for h in range(6)
        ]
        return {"days": [{"hours": hours}]}


def test_fill_fetches_only_uncovered_outdoor_games_and_is_read_back(tmp_path: Path) -> None:
    from gbsv_nfl.canonical.venues import resolve_venue
    from gbsv_nfl.pipeline.forecast_weather import FILL_BLOB, fill_missing_forecasts

    blobs = _Blobs()
    fetch = _Fetch()
    records = [
        _record("buf", NOV22, "BUF00"),
        _record("det", NOV22, "DET00", roof="dome"),  # indoor: never fetched
        _record("far", NOW + timedelta(days=9), "CHI98"),  # beyond 7-day window
    ]
    summary = fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=fetch, now_utc=NOW
    )
    assert summary["fetched"] == 1 and len(fetch.calls) == 1
    assert FILL_BLOB in blobs.store
    venue = resolve_venue("BUF00").venue_id
    loaded = load_snapshot(tmp_path, NOW + timedelta(minutes=1), blobs)
    pick = __import__(
        "gbsv_nfl.pipeline.forecast_weather", fromlist=["pick_forecast"]
    ).pick_forecast(loaded, venue, NOV22, NOW + timedelta(minutes=1))
    assert pick is not None and pick.temp is not None and pick.wind == 9.0
    # Covered now: a second run makes no call.
    again = fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=fetch,
        now_utc=NOW + timedelta(minutes=1),
    )
    assert again["fetched"] == 0 and again["covered"] == 1 and len(fetch.calls) == 1


def test_fill_refreshes_stale_forecasts_only_when_asked(tmp_path: Path) -> None:
    from gbsv_nfl.canonical.venues import resolve_venue
    from gbsv_nfl.pipeline.forecast_weather import (
        FILL_REFRESH_AFTER,
        fill_missing_forecasts,
        pick_forecast,
    )

    blobs = _Blobs()
    fetch = _Fetch()
    records = [_record("buf", NOV22, "BUF00")]
    fill_missing_forecasts(records, data_dir=tmp_path, container=blobs, fetcher=fetch, now_utc=NOW)
    assert len(fetch.calls) == 1
    later = NOW + FILL_REFRESH_AFTER + timedelta(minutes=1)
    # Default (no refresh_after): an old but usable forecast is never re-fetched.
    kept = fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=fetch, now_utc=later
    )
    assert kept["fetched"] == 0 and kept["refreshed"] == 0 and len(fetch.calls) == 1
    # Not stale yet: no refresh even when asked.
    early = fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=fetch,
        now_utc=NOW + FILL_REFRESH_AFTER - timedelta(minutes=1),
        refresh_after=FILL_REFRESH_AFTER,
    )
    assert early["refreshed"] == 0 and len(fetch.calls) == 1
    # Stale and asked: re-fetched, and the board now picks the newer ingestion.
    fresh = fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=fetch, now_utc=later,
        refresh_after=FILL_REFRESH_AFTER,
    )
    assert fresh["refreshed"] == 1 and fresh["fetched"] == 1 and len(fetch.calls) == 2
    venue = resolve_venue("BUF00").venue_id
    pick = pick_forecast(load_snapshot(tmp_path, later, blobs), venue, NOV22, later)
    assert pick is not None and pick.ingested_at_utc == later
    # Point in time: the blob keeps the newest ingestion per venue/hour (as write_snapshot
    # does), so as of before the refresh nothing is returned, and never the later one.
    as_of = later - timedelta(minutes=2)
    assert pick_forecast(load_snapshot(tmp_path, as_of, blobs), venue, NOV22, as_of) is None


def test_fill_fetches_missing_before_refreshing_and_caps_refreshes(tmp_path: Path) -> None:
    from gbsv_nfl.pipeline.forecast_weather import FILL_REFRESH_AFTER, fill_missing_forecasts

    blobs = _Blobs()
    fetch = _Fetch()
    old = [_record("buf", NOV22, "BUF00"), _record("chi", NOV22, "CHI98")]
    fill_missing_forecasts(old, data_dir=tmp_path, container=blobs, fetcher=fetch, now_utc=NOW)
    assert len(fetch.calls) == 2
    later = NOW + FILL_REFRESH_AFTER + timedelta(hours=1)
    new_game = _record("gb", NOV22 + timedelta(hours=3), "GNB00")
    fetch.calls.clear()
    summary = fill_missing_forecasts(
        [*old, new_game], data_dir=tmp_path, container=blobs, fetcher=fetch, now_utc=later,
        refresh_after=FILL_REFRESH_AFTER, max_refreshes=1,
    )
    # The uncovered game is fetched first; then only one of the two stale games refreshes.
    assert summary["fetched"] == 2 and summary["refreshed"] == 1
    assert {"game_id": "chi", "reason": "refresh cap"} in summary["skipped"]
    from gbsv_nfl.canonical.venues import resolve_venue

    gb = resolve_venue("GNB00")
    assert fetch.calls[0] == (gb.latitude, gb.longitude)  # missing before stale
    # With room for one fetch only, it goes to the uncovered game, never a refresh.
    fetch.calls.clear()
    one = fill_missing_forecasts(
        [*old, _record("kc", NOV22 + timedelta(hours=4), "KAN00")], data_dir=tmp_path,
        container=blobs, fetcher=fetch, now_utc=later, refresh_after=FILL_REFRESH_AFTER,
        max_fetches=1,
    )
    kc = resolve_venue("KAN00")
    assert fetch.calls == [(kc.latitude, kc.longitude)] and one["refreshed"] == 0
    # The overall cap also bounds refreshes.
    capped = fill_missing_forecasts(
        [*old, new_game], data_dir=tmp_path, container=blobs, fetcher=fetch,
        now_utc=later + FILL_REFRESH_AFTER + timedelta(hours=1),
        refresh_after=FILL_REFRESH_AFTER, max_fetches=1,
    )
    assert capped["fetched"] == 1 and capped["refreshed"] == 1


class _Scripted(_Fetch):
    """Per-call behaviour: "ok", "fail", "stale" (provider stale cache) or "partial"."""

    def __init__(self, script: list[str]) -> None:
        super().__init__()
        self.script = script

    def fetch_hourly(self, lat: float, lon: float, start: datetime, end: datetime) -> Any:
        from gbsv_nfl.providers.base import ProviderResponse

        mode = self.script[len(self.calls)] if len(self.calls) < len(self.script) else "ok"
        data = super().fetch_hourly(lat, lon, start, end)
        if mode == "fail":
            raise RuntimeError("500 Server Error")
        if mode == "partial":
            for hour in data["days"][0]["hours"]:
                hour["windspeed"] = None
        quota = {"cache": "stale"} if mode == "stale" else {}
        return ProviderResponse(200, data, quota, raw_payload_ref=f"raw/vc/{len(self.calls)}.json")


def test_fill_counts_failed_attempts_against_both_caps(tmp_path: Path) -> None:
    from gbsv_nfl.pipeline.forecast_weather import FILL_REFRESH_AFTER, fill_missing_forecasts

    blobs = _Blobs()
    games = [_record(f"g{i}", NOV22 + timedelta(hours=i), v)
             for i, v in enumerate(["BUF00", "CHI98", "GNB00", "KAN00"])]
    fill_missing_forecasts(games, data_dir=tmp_path, container=blobs, fetcher=_Fetch(), now_utc=NOW)
    later = NOW + FILL_REFRESH_AFTER + timedelta(hours=1)
    failing = _Scripted(["fail"] * 10)
    summary = fill_missing_forecasts(
        games, data_dir=tmp_path, container=blobs, fetcher=failing, now_utc=later,
        refresh_after=FILL_REFRESH_AFTER, max_refreshes=2,
    )
    assert len(failing.calls) == 2 and summary["attempts"] == 2 and summary["refreshed"] == 0
    failing = _Scripted(["fail"] * 10)
    capped = fill_missing_forecasts(
        games, data_dir=tmp_path, container=blobs, fetcher=failing, now_utc=later,
        refresh_after=FILL_REFRESH_AFTER, max_fetches=1,
    )
    assert len(failing.calls) == 1 and capped["attempts"] == 1


def test_fill_rejects_provider_stale_cache_and_stops(tmp_path: Path) -> None:
    from gbsv_nfl.pipeline.forecast_weather import FILL_BLOB, fill_missing_forecasts

    blobs = _Blobs()
    stale = _Scripted(["stale", "ok"])
    records = [_record("buf", NOV22, "BUF00"), _record("chi", NOV22, "CHI98")]
    summary = fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=stale, now_utc=NOW
    )
    # Old data is never stamped as freshly ingested, and the run stops like a 429.
    assert len(stale.calls) == 1 and summary["fetched"] == 0
    assert {"game_id": "chi", "reason": "rate limited"} in summary["skipped"]
    assert FILL_BLOB not in blobs.store


def test_incomplete_refresh_never_replaces_a_usable_forecast(tmp_path: Path) -> None:
    from gbsv_nfl.canonical.venues import resolve_venue
    from gbsv_nfl.pipeline.forecast_weather import (
        FILL_REFRESH_AFTER,
        fill_missing_forecasts,
        pick_forecast,
    )

    blobs = _Blobs()
    records = [_record("buf", NOV22, "BUF00")]
    fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=_Fetch(), now_utc=NOW
    )
    later = NOW + FILL_REFRESH_AFTER + timedelta(hours=1)
    fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=_Scripted(["partial"]),
        now_utc=later, refresh_after=FILL_REFRESH_AFTER,
    )
    venue = resolve_venue("BUF00").venue_id
    pick = pick_forecast(load_snapshot(tmp_path, later, blobs), venue, NOV22, later)
    assert pick is not None and pick.wind == 9.0 and pick.ingested_at_utc == NOW


def test_fill_blob_read_failure_never_overwrites_stored_forecasts(tmp_path: Path) -> None:
    from gbsv_nfl.pipeline.forecast_weather import FILL_BLOB, fill_missing_forecasts

    blobs = _Blobs()
    fill_missing_forecasts(
        [_record("buf", NOV22, "BUF00")], data_dir=tmp_path, container=blobs,
        fetcher=_Fetch(), now_utc=NOW,
    )
    stored = blobs.store[FILL_BLOB]

    class Flaky(_Blobs):
        reads = 0

        def download_blob(self, name: str) -> bytes | None:
            self.reads += 1
            if self.reads > 1:  # the coverage read works, the pre-write read fails
                raise ConnectionError("TEST_ONLY transient blob read failure")
            return super().download_blob(name)

    flaky = Flaky()
    flaky.store = dict(blobs.store)
    summary = fill_missing_forecasts(
        [_record("chi", NOV22, "CHI98")], data_dir=tmp_path, container=flaky,
        fetcher=_Fetch(), now_utc=NOW + timedelta(minutes=5),
    )
    assert summary["fetched"] == 1
    assert {"reason": "fill blob read failed; not overwritten"} in summary["skipped"]
    assert flaky.store[FILL_BLOB] == stored


def test_fill_rows_keep_their_raw_payload_reference(tmp_path: Path) -> None:
    from gbsv_nfl.pipeline.forecast_weather import FILL_BLOB, fill_missing_forecasts

    blobs = _Blobs()
    fill_missing_forecasts(
        [_record("buf", NOV22, "BUF00")], data_dir=tmp_path, container=blobs,
        fetcher=_Scripted(["ok"]), now_utc=NOW,
    )
    rows = json.loads(blobs.store[FILL_BLOB])["observations"]
    assert rows and all(row["source_ref"] == "raw/vc/1.json" for row in rows)
    loaded = load_snapshot(tmp_path, NOW + timedelta(minutes=1), blobs)
    assert {obs.source_ref for obs in loaded} == {"raw/vc/1.json"}


def test_fill_stops_on_rate_limit_and_writes_nothing(tmp_path: Path) -> None:
    from gbsv_nfl.pipeline.forecast_weather import fill_missing_forecasts

    blobs = _Blobs()
    fetch = _Fetch(fail="429 Too Many Requests")
    records = [_record("buf", NOV22, "BUF00"), _record("chi", NOV22, "CHI98")]
    summary = fill_missing_forecasts(
        records, data_dir=tmp_path, container=blobs, fetcher=fetch, now_utc=NOW
    )
    assert len(fetch.calls) == 1 and summary["fetched"] == 0
    assert blobs.store == {}


def test_readiness_index_slice_tolerates_server_terminated_connection() -> None:
    store = SqlObservationStore(server="s", database="d")
    conn = _Conn(["paused", "paused"])
    conn.resume_error = (
        "('HY000', '[HY000] Unspecified error occurred on SQL Server. "
        "Connection may have been terminated by the server. (0) (SQLExecDirectW)')"
    )
    store._connection = conn

    def reconnect() -> _Conn:
        store._connection = conn
        return conn

    store._get_connection = reconnect  # type: ignore[method-assign]
    result = store.readiness_index_step(max_minutes=3)
    assert conn.closed and result["state"] == "paused" and result["index_ready"] is False
