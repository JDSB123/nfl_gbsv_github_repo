"""Odds retention: archive-then-delete of long-finished games. SYNTHETIC TEST-ONLY rows."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest

from gbsv_nfl.storage import odds_retention as r

NOW = datetime(2026, 12, 6, 3, 0, tzinfo=UTC)
# Canonical-shaped ids (production ids are nfl-<uuid5>; the season comes from the schedule).
OLD = "nfl-00000000-0000-5000-8000-000000000001"  # kickoff 20 days ago -> eligible
RECENT = "nfl-00000000-0000-5000-8000-000000000002"  # 11 days ago: post-game closing may read
FUTURE = "nfl-00000000-0000-5000-8000-000000000003"
UNKNOWN = "nfl-00000000-0000-5000-8000-0000000000ff"  # not in any loaded schedule
SCHEDULE = {
    OLD: r.ScheduledGame(2026, NOW - timedelta(days=20)),
    RECENT: r.ScheduledGame(2026, NOW - timedelta(days=11)),
    FUTURE: r.ScheduledGame(2026, NOW + timedelta(days=8)),
}


class FakeCursor:
    def __init__(self, db: FakeDb) -> None:
        self.db = db
        self._rows: list[tuple[Any, ...]] = []
        self.rowcount = 0

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> FakeCursor:
        self.db.statements.append(sql)
        self.db.timeouts.append((sql.split()[0], self.db.timeout))
        if sql == r.INVENTORY_SQL:
            groups: dict[str | None, list[dict[str, Any]]] = {}
            for row in self.db.rows.values():
                groups.setdefault(row["game_id"], []).append(row)
            self._rows = [
                (
                    gid,
                    len(rows),
                    min(x["provider_timestamp_date"] for x in rows),
                    max(x["provider_timestamp_date"] for x in rows),
                )
                for gid, rows in groups.items()
            ]
        elif sql == r.SELECT_GAME_SQL:
            (gid,) = params
            self._rows = [
                (x["observation_id"], x["provider_timestamp_date"], x["created_at"], x["json"])
                for x in sorted(self.db.rows.values(), key=lambda x: x["observation_id"])
                if x["game_id"] == gid
            ]
            # A row written after the read must never be deleted unarchived.
            if self.db.insert_after_read:
                self.db.add(gid, "zz-late")
        elif sql.startswith("DELETE FROM odds_observations"):
            gid, *ids = params
            self.db.delete_calls += 1
            if self.db.fail_delete_at == self.db.delete_calls:
                raise RuntimeError("delete failed")
            hit = [i for i in ids if i in self.db.rows and self.db.rows[i]["game_id"] == gid]
            for i in hit:
                del self.db.rows[i]
            self.rowcount = len(hit)
        else:  # pragma: no cover - unexpected SQL
            raise AssertionError(sql)
        return self

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows, self._rows = self._rows, []
        return rows

    def fetchmany(self, n: int) -> list[tuple[Any, ...]]:
        rows, self._rows = self._rows[:n], self._rows[n:]
        return rows


class FakeDb:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.statements: list[str] = []
        self.commits = 0
        self.rollbacks = 0
        self.insert_after_read = False
        self.fail_delete_at: int | None = None
        self.delete_calls = 0
        self.timeout = 0  # pyodbc Connection.timeout (0 = none)
        self.timeouts: list[tuple[str, int]] = []

    def add(self, game_id: str | None, oid: str) -> None:
        payload = json.dumps({"observation_id": oid, "game_id": game_id, "line": -3.5, "note": "é"})
        self.rows[oid] = {
            "observation_id": oid,
            "game_id": game_id,
            "provider_timestamp_date": date(2026, 11, 10),
            "created_at": datetime(2026, 11, 10, 12, 0, 1, 123000),  # naive UTC (GETUTCDATE)
            "json": payload,
        }

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.corrupt = False
        self.fail_uploads_with: str | None = None  # name fragment whose uploads fail

    def _check(self, name: str) -> None:
        if self.fail_uploads_with and self.fail_uploads_with in name:
            raise OSError(f"upload refused: {name}")

    def upload_blob(self, name: str, data: bytes) -> None:
        self._check(name)
        self.blobs[name] = data

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None:
        self._check(name)
        assert etag is None
        if name in self.blobs:
            raise FileExistsError(name)  # If-None-Match: * semantics
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        data = self.blobs.get(name)
        if data is not None and self.corrupt and name.endswith(".jsonl.gz"):
            return gzip.compress(b'{"observation_id":"x"}\n')
        return data

    def list_blobs(self) -> Iterator[str]:
        return iter(list(self.blobs))


class BrokenListing(FakeContainer):
    def list_blobs(self) -> Iterator[str]:
        raise OSError("listing failed")


def _db() -> FakeDb:
    db = FakeDb()
    for i in range(2500):  # > DELETE_CHUNK and > one FETCH_BATCH
        db.add(OLD, f"old-{i:05d}")
    for gid in (RECENT, FUTURE, UNKNOWN, None):
        db.add(gid, f"keep-{gid}")
    return db


def _loader(seasons: set[int]) -> tuple[dict[str, r.ScheduledGame], set[int]]:
    assert seasons == {2025, 2026}  # from the 2026-11 provider dates
    return SCHEDULE, {2026}  # 2025 schedule "unavailable"


def _old_rows(db: FakeDb) -> int:
    return sum(row["game_id"] == OLD for row in db.rows.values())


def test_decide_keeps_everything_without_a_known_old_kickoff() -> None:
    inv = r.read_inventory(_db())
    by_id = {d.game_id: d for d in r.decide(inv, SCHEDULE, NOW)}
    assert by_id[OLD].eligible and by_id[OLD].rows == 2500 and by_id[OLD].season == 2026
    assert by_id[RECENT].reason == "within_retention"
    assert by_id[FUTURE].reason == "within_retention"
    assert by_id[UNKNOWN].reason == "not_in_schedule"
    assert by_id[None].reason == "null_game_id"
    naive = {OLD: r.ScheduledGame(2026, datetime(2026, 11, 1, 18, 0))}
    (d,) = [x for x in r.decide(inv, naive, NOW) if x.game_id == OLD]
    assert not d.eligible and d.reason == "naive_kickoff"


def test_seasons_cover_both_sides_of_the_new_year() -> None:
    inv = [
        r.GameInventory("g", 1, "2026-01-05", "2026-02-09"),
        r.GameInventory(None, 1, None, None),
    ]
    assert r.seasons_to_load(inv) == {2025, 2026}


def test_retention_window_cannot_be_shortened_below_post_game_reads() -> None:
    with pytest.raises(ValueError, match="post-game closing"):
        r.decide([], {}, NOW, retention_days=9)
    with pytest.raises(ValueError, match="timezone-aware"):
        r.decide([], {}, datetime(2026, 12, 6))


def test_run_ids_do_not_collide_within_a_second() -> None:
    ids = {r.new_run_id(NOW) for _ in range(50)}
    assert len(ids) == 50 and all(i.startswith("20261206T030000Z-") for i in ids)


def test_dry_run_reads_and_plans_but_never_archives_or_deletes() -> None:
    db, box = _db(), FakeContainer()
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN1")
    assert report.mode == "dry_run" and report.games_eligible == 1 and report.ok
    assert report.rows_eligible == 2500 and report.rows_deleted == 0
    assert report.seasons_requested == [2025, 2026] and report.seasons_loaded == [2026]
    assert len(db.rows) == 2504 and not any(s.startswith("DELETE") for s in db.statements)
    assert list(box.blobs) == [f"{r.PLAN_PREFIX}RUN1.json"]
    assert r.migration_blocked_reason(box) is None  # a plan is not a purge
    assert "ODDS_RETENTION: mode=dry_run" in report.summary()


def test_apply_archives_losslessly_then_deletes_only_archived_rows() -> None:
    db, box = _db(), FakeContainer()
    originals = {oid: dict(row) for oid, row in db.rows.items() if row["game_id"] == OLD}
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN2", apply=True)
    assert report.ok and report.games_done == 1
    assert report.rows_archived == 2500 and report.rows_deleted == 2500
    assert _old_rows(db) == 0
    assert len(db.rows) == 4  # every kept game untouched
    name = r.archive_blob_name(2026, OLD, "RUN2")
    assert name == f"archive/odds_observations/v1/season=2026/{OLD}/RUN2.jsonl.gz"
    lines = gzip.decompress(box.blobs[name]).decode("utf-8").splitlines()
    assert len(lines) == 2500
    for line in lines:
        record = json.loads(line)
        assert set(record) == set(r.ARCHIVE_COLUMNS)
        original = originals[record["observation_id"]]
        assert record["observation_json"] == original["json"]  # byte-for-byte payload
        assert record["provider_timestamp_date"] == "2026-11-10"
        assert record["created_at"] == "2026-11-10T12:00:01.123000+00:00"  # explicit UTC
    assert f"{r.MANIFEST_PREFIX}RUN2.started.json" in box.blobs
    manifest = json.loads(box.blobs[f"{r.MANIFEST_PREFIX}RUN2.json"])
    assert manifest["rows_deleted"] == 2500 and manifest["results"][0]["status"] == "done"
    assert manifest["results"][0]["verified"] is True
    assert r.migration_blocked_reason(box) == "odds_retention_has_run"
    assert db.commits == 3  # one transaction per delete chunk (2500 / 1000)


def test_a_row_written_after_the_read_is_kept() -> None:
    db, box = _db(), FakeContainer()
    db.insert_after_read = True
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN3", apply=True)
    assert report.rows_deleted == 2500
    assert "zz-late" in db.rows  # not archived, so not deleted


def test_verification_failure_deletes_nothing() -> None:
    db, box = _db(), FakeContainer()
    box.corrupt = True
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN4", apply=True)
    assert report.failures == 1 and report.rows_deleted == 0 and not report.ok
    assert _old_rows(db) == 2500
    (result,) = report.results
    assert result.status == "failed" and "sha256 mismatch" in (result.error or "")
    assert db.rollbacks == 1


def test_existing_archive_is_never_overwritten() -> None:
    db, box = _db(), FakeContainer()
    name = r.archive_blob_name(2026, OLD, "RUN5")
    box.blobs[name] = b"earlier"
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN5", apply=True)
    assert report.failures == 1 and box.blobs[name] == b"earlier"
    assert "FileExistsError" in (report.results[0].error or "")
    assert _old_rows(db) == 2500


def test_a_failed_delete_chunk_is_reported_partial_and_a_rerun_finishes() -> None:
    db, box = _db(), FakeContainer()
    db.fail_delete_at = 2  # first 1,000 committed, then the second chunk fails
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN6", apply=True)
    (result,) = report.results
    assert result.status == "partial" and result.verified and result.rows_deleted == 1000
    assert result.archive_blob and result.archive_sha256  # archive metadata kept
    assert report.failures == 1 and report.rows_deleted == 1000 and report.rows_archived == 2500
    assert _old_rows(db) == 1500
    manifest = json.loads(box.blobs[f"{r.MANIFEST_PREFIX}RUN6.json"])
    assert manifest["rows_deleted"] == 1000 and manifest["results"][0]["status"] == "partial"
    db.fail_delete_at = None
    again = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN7", apply=True)
    assert again.ok and again.rows_deleted == 1500 and _old_rows(db) == 0


def test_no_delete_without_the_started_marker() -> None:
    db, box = _db(), FakeContainer()
    box.fail_uploads_with = ".started.json"
    with pytest.raises(OSError, match="upload refused"):
        r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN8", apply=True)
    assert _old_rows(db) == 2500 and not any(s.startswith("DELETE") for s in db.statements)


def test_manifest_write_failures_fail_the_run() -> None:
    db, box = _db(), FakeContainer()
    box.fail_uploads_with = f"{r.MANIFEST_PREFIX}RUN9.json"
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN9", apply=True)
    assert report.failures == 0 and report.manifest_failures == 2 and not report.ok
    assert "manifest_failures=2" in report.summary()


def test_budget_stops_before_the_next_game_and_a_rerun_resumes() -> None:
    db, box = _db(), FakeContainer()
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUNA", apply=True, max_games=0)
    assert report.stopped_by_budget and report.rows_deleted == 0
    ticks = iter([0.0, 10_000.0, 10_000.0, 10_000.0])
    report = r.run_retention(
        db,
        box,
        _loader,
        now_utc=NOW,
        run_id="RUNB",
        apply=True,
        max_minutes=1,
        clock=lambda: next(ticks),
    )
    assert report.stopped_by_budget and report.rows_deleted == 0
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUNC", apply=True)
    assert report.rows_deleted == 2500
    again = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUND", apply=True)
    assert again.games_eligible == 0 and again.rows_deleted == 0


def test_apply_requires_the_archive_container() -> None:
    with pytest.raises(RuntimeError, match="blob container"):
        r.run_retention(_db(), None, _loader, now_utc=NOW, run_id="X", apply=True)


def test_migration_guard_fails_closed() -> None:
    assert r.migration_blocked_reason(None) == "odds_retention_state_unverifiable"
    assert r.migration_blocked_reason(BrokenListing()) == "odds_retention_state_unverifiable"
    box = FakeContainer()
    assert r.migration_blocked_reason(box) is None
    box.blobs[f"{r.MANIFEST_PREFIX}R.started.json"] = b"{}"  # an apply that died mid-run
    assert r.migration_blocked_reason(box) == "odds_retention_has_run"


def test_job_arguments_are_bounded() -> None:
    from gbsv_nfl.batch.odds_retention_job import parse_args

    args = parse_args([])
    assert args.apply is False and args.max_games is None and args.max_minutes == 120.0
    assert parse_args(["--apply", "--max-games", "5"]).apply is True
    # 150 + inventory + one stalled game overran the 180-min replica timeout (2026-12-07).
    for bad in (["--max-games", "0"], ["--max-minutes", "150"], ["--max-minutes", "200"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_batch_job_dispatches_odds_retention(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl import batch_job
    from gbsv_nfl.batch import odds_retention_job

    seen: list[list[str]] = []
    manifest_failures = [0]

    def fake(argv: list[str]) -> r.RetentionReport:
        seen.append(argv)
        report = r.RetentionReport(r.RULE_ID, "R", "dry_run", "", "", 14)
        report.manifest_failures = manifest_failures[0]
        return report

    monkeypatch.setattr(odds_retention_job, "run_odds_retention_once", fake)
    monkeypatch.setattr("gbsv_nfl.telemetry.configure_telemetry", lambda: None)
    monkeypatch.setattr("gbsv_nfl.telemetry.flush_telemetry", lambda: None)
    assert "odds-retention" in batch_job.KINDS
    assert batch_job.main(["odds-retention", "--max-games", "3"]) == 0
    assert seen == [["--max-games", "3"]]
    manifest_failures[0] = 1
    assert batch_job.main(["odds-retention"]) == 1


def test_sqlite_remigration_is_refused_once_a_purge_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    import azure.functions as func

    import function_app
    from gbsv_nfl.storage import blob_sync, sql_migration, sql_observations

    box: FakeContainer | None = FakeContainer()
    calls: list[dict[str, Any]] = []

    class Cfg:
        sql_server_name = "test-only-server"
        sql_database_name = "test-only-db"

    class Store:
        def __init__(self, **_: Any) -> None: ...

        def close(self) -> None: ...

    def fake_migrate(store: Any, **kw: Any) -> dict[str, bool]:
        calls.append(kw)
        return {"ok": True}

    monkeypatch.setattr(function_app, "Settings", Cfg)
    monkeypatch.setattr(sql_observations, "SqlObservationStore", Store)
    monkeypatch.setattr(blob_sync, "open_container", lambda: box)
    monkeypatch.setattr(sql_migration, "migrate_chunk", fake_migrate)

    def post(query: str) -> func.HttpResponse:
        req = func.HttpRequest(
            method="POST",
            url=f"https://localhost/api/admin/sql-migrate?{query}",
            body=b"",
            params=dict(p.split("=") for p in query.split("&") if p),
        )
        response: func.HttpResponse = function_app.admin_sql_migrate(req)
        return response

    assert post("action=migrate").status_code == 200  # no purge yet
    assert box is not None
    box.blobs[f"{r.MANIFEST_PREFIX}RUN.started.json"] = b"{}"
    refused = post("action=migrate")
    assert refused.status_code == 409
    assert json.loads(refused.get_body())["error"] == "odds_retention_has_run"
    assert post("action=migrate&dry_run=true").status_code == 200
    assert post("action=migrate&allow_after_retention=true").status_code == 200
    box = None  # no container: the state cannot be checked, so refuse
    unverifiable = post("action=migrate")
    assert unverifiable.status_code == 409
    assert json.loads(unverifiable.get_body())["error"] == "odds_retention_state_unverifiable"
    assert len(calls) == 3


def test_statement_timeout_bounds_game_statements_not_the_inventory() -> None:
    db, box = _db(), FakeContainer()
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUNT", apply=True)
    assert report.ok and report.rows_deleted == 2500
    assert db.timeouts[0] == ("SELECT", 0)  # the ~8 min inventory is not bounded
    assert all(t == r.STATEMENT_TIMEOUT_S == 600 for _, t in db.timeouts[1:])
    plan = _db()
    r.run_retention(plan, box, _loader, now_utc=NOW, run_id="RUNP")
    assert plan.timeout == 0  # a dry run leaves the connection alone


def test_a_game_past_its_deadline_stops_partial_and_a_rerun_finishes() -> None:
    db, box = _db(), FakeContainer()
    now = [0.0]

    def clock() -> float:
        # Each delete chunk "takes" 150 min: chunk 1 commits, then the 100-min deadline passes.
        if db.delete_calls:
            now[0] = 150.0 * 60 * db.delete_calls
        return now[0]

    report = r.run_retention(
        db, box, _loader, now_utc=NOW, run_id="RUNG", apply=True, max_minutes=60, clock=clock
    )
    (result,) = report.results
    assert result.status == "partial" and result.verified
    assert result.rows_deleted == r.DELETE_CHUNK and "deadline" in (result.error or "")
    assert report.failures == 1 and not report.ok and _old_rows(db) == 1500
    again = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUNH", apply=True)
    assert again.ok and again.rows_deleted == 1500 and _old_rows(db) == 0


def test_run_budget_is_capped_inside_the_180_minute_job_timeout() -> None:
    assert r.MAX_MINUTES_CAP + r.GAME_GRACE_MINUTES <= 165
    for bad in (0, 150):
        with pytest.raises(ValueError, match="max_minutes"):
            r.run_retention(
                _db(), FakeContainer(), _loader, now_utc=NOW, run_id="X", max_minutes=bad
            )


def test_job_passes_the_capped_default_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl import settings as settings_module
    from gbsv_nfl.batch import odds_retention_job
    from gbsv_nfl.storage import blob_sync, sql_observations

    seen: dict[str, object] = {}

    class Store:
        def __init__(self, **_: object) -> None:
            pass

        def _get_connection(self) -> FakeDb:
            return FakeDb()

        def close(self) -> None:
            seen["closed"] = True

    class Cfg:
        sql_server_name = "srv"
        sql_database_name = "db"

    def fake_run(*_: object, **kwargs: object) -> r.RetentionReport:
        seen["max_minutes"] = kwargs["max_minutes"]
        return r.RetentionReport(
            rule_id=r.RULE_ID,
            run_id="R",
            mode="dry_run",
            now_utc="2026-12-07T00:00:00+00:00",
            cutoff_kickoff_utc="2026-11-23T00:00:00+00:00",
            retention_days_after_kickoff=14,
        )

    monkeypatch.setattr(settings_module, "Settings", Cfg)
    monkeypatch.setattr(sql_observations, "SqlObservationStore", Store)
    monkeypatch.setattr(blob_sync, "open_container", lambda: None)
    monkeypatch.setattr(odds_retention_job, "run_retention", fake_run)

    odds_retention_job.run_odds_retention_once([])
    assert seen == {"max_minutes": 120.0, "closed": True}
