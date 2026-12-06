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
OLD = "2026_10_DAL_PHI"  # kickoff 20 days ago -> eligible
RECENT = "2026_13_KC_BUF"  # kickoff 11 days ago -> post-game closing may still read it
FUTURE = "2026_15_NE_MIA"
KICKOFFS = {
    OLD: NOW - timedelta(days=20),
    RECENT: NOW - timedelta(days=11),
    FUTURE: NOW + timedelta(days=8),
}


class FakeCursor:
    def __init__(self, db: FakeDb) -> None:
        self.db = db
        self._rows: list[tuple[Any, ...]] = []
        self.rowcount = 0

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> FakeCursor:
        self.db.statements.append(sql)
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
            if self.db.fail_delete:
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
        self.fail_delete = False

    def add(self, game_id: str | None, oid: str) -> None:
        payload = json.dumps({"observation_id": oid, "game_id": game_id, "line": -3.5, "note": "é"})
        self.rows[oid] = {
            "observation_id": oid,
            "game_id": game_id,
            "provider_timestamp_date": date(2026, 11, 10),
            "created_at": datetime(2026, 11, 10, 12, 0, 1, 123000),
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

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        data = self.blobs.get(name)
        if data is not None and self.corrupt and name.endswith(".jsonl.gz"):
            return gzip.compress(b'{"observation_id":"x"}\n')
        return data

    def list_blobs(self) -> Iterator[str]:
        return iter(list(self.blobs))


def _db() -> FakeDb:
    db = FakeDb()
    for i in range(2500):  # > DELETE_CHUNK and > one FETCH_BATCH
        db.add(OLD, f"old-{i:05d}")
    for gid in (RECENT, FUTURE, "2026_99_XXX", None):
        db.add(gid, f"keep-{gid}")
    db.add("2019_01_AAA_BBB", "keep-season-2019")
    return db


def _loader(seasons: set[int]) -> tuple[dict[str, datetime], set[int]]:
    return KICKOFFS, {s for s in seasons if s == 2026}  # 2019 schedule "unavailable"


def test_decide_keeps_everything_without_a_known_old_kickoff() -> None:
    inv = r.read_inventory(_db())
    by_id = {d.game_id: d for d in r.decide(inv, KICKOFFS, {2026}, NOW)}
    assert by_id[OLD].eligible and by_id[OLD].rows == 2500
    assert by_id[RECENT].reason == "within_retention"
    assert by_id[FUTURE].reason == "within_retention"
    assert by_id["2026_99_XXX"].reason == "unparseable_game_id"
    assert by_id[None].reason == "null_game_id"
    assert by_id["2019_01_AAA_BBB"].reason == "schedule_unavailable"
    naive = {OLD: datetime(2026, 11, 1, 18, 0)}
    (d,) = [x for x in r.decide(inv, naive, {2026}, NOW) if x.game_id == OLD]
    assert not d.eligible and d.reason == "naive_kickoff"


def test_retention_window_cannot_be_shortened_below_post_game_reads() -> None:
    with pytest.raises(ValueError, match="post-game closing"):
        r.decide([], {}, set(), NOW, retention_days=9)
    with pytest.raises(ValueError, match="timezone-aware"):
        r.decide([], {}, set(), datetime(2026, 12, 6))


def test_dry_run_reads_and_plans_but_never_archives_or_deletes() -> None:
    db, box = _db(), FakeContainer()
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN1")
    assert report.mode == "dry_run" and report.games_eligible == 1
    assert report.rows_eligible == 2500 and report.rows_deleted == 0
    assert len(db.rows) == 2505 and not any(s.startswith("DELETE") for s in db.statements)
    assert list(box.blobs) == [f"{r.PLAN_PREFIX}RUN1.json"]
    assert not r.retention_has_run(box)  # a plan is not a purge
    assert "ODDS_RETENTION: mode=dry_run" in report.summary()


def test_apply_archives_losslessly_then_deletes_only_archived_rows() -> None:
    db, box = _db(), FakeContainer()
    originals = {oid: dict(row) for oid, row in db.rows.items() if row["game_id"] == OLD}
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN2", apply=True)
    assert report.failures == 0 and report.games_done == 1
    assert report.rows_archived == 2500 and report.rows_deleted == 2500
    assert not any(row["game_id"] == OLD for row in db.rows.values())
    assert len(db.rows) == 5  # every kept game untouched
    name = r.archive_blob_name(OLD, "RUN2")
    assert name == "archive/odds_observations/v1/season=2026/2026_10_DAL_PHI/RUN2.jsonl.gz"
    lines = gzip.decompress(box.blobs[name]).decode("utf-8").splitlines()
    assert len(lines) == 2500
    for line in lines:
        record = json.loads(line)
        assert set(record) == set(r.ARCHIVE_COLUMNS)
        original = originals[record["observation_id"]]
        assert record["observation_json"] == original["json"]  # byte-for-byte payload
        assert record["provider_timestamp_date"] == "2026-11-10"
        assert record["created_at"] == "2026-11-10T12:00:01.123000"
    manifest = json.loads(box.blobs[f"{r.MANIFEST_PREFIX}RUN2.json"])
    assert manifest["rows_deleted"] == 2500 and manifest["results"][0]["verified"] is True
    assert r.retention_has_run(box)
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
    assert report.failures == 1 and report.rows_deleted == 0
    assert sum(row["game_id"] == OLD for row in db.rows.values()) == 2500
    assert "sha256 mismatch" in (report.results[0].error or "")
    assert db.rollbacks == 1


def test_existing_archive_is_never_overwritten() -> None:
    db, box = _db(), FakeContainer()
    box.blobs[r.archive_blob_name(OLD, "RUN5")] = b"earlier"
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN5", apply=True)
    assert report.failures == 1 and box.blobs[r.archive_blob_name(OLD, "RUN5")] == b"earlier"
    assert sum(row["game_id"] == OLD for row in db.rows.values()) == 2500


def test_budget_stops_before_the_next_game_and_a_rerun_resumes() -> None:
    db, box = _db(), FakeContainer()
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN6", apply=True, max_games=0)
    assert report.stopped_by_budget and report.rows_deleted == 0
    ticks = iter([0.0, 10_000.0, 10_000.0, 10_000.0])
    report = r.run_retention(
        db,
        box,
        _loader,
        now_utc=NOW,
        run_id="RUN7",
        apply=True,
        max_minutes=1,
        clock=lambda: next(ticks),
    )
    assert report.stopped_by_budget and report.rows_deleted == 0
    report = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN8", apply=True)
    assert report.rows_deleted == 2500
    again = r.run_retention(db, box, _loader, now_utc=NOW, run_id="RUN9", apply=True)
    assert again.games_eligible == 0 and again.rows_deleted == 0


def test_apply_requires_the_archive_container() -> None:
    with pytest.raises(RuntimeError, match="blob container"):
        r.run_retention(_db(), None, _loader, now_utc=NOW, run_id="X", apply=True)


def test_job_arguments_are_bounded() -> None:
    from gbsv_nfl.batch.odds_retention_job import parse_args

    args = parse_args([])
    assert args.apply is False and args.max_games is None and args.max_minutes == 150.0
    assert parse_args(["--apply", "--max-games", "5"]).apply is True
    for bad in (["--max-games", "0"], ["--max-minutes", "200"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_batch_job_dispatches_odds_retention(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl import batch_job
    from gbsv_nfl.batch import odds_retention_job

    seen: list[list[str]] = []

    def fake(argv: list[str]) -> r.RetentionReport:
        seen.append(argv)
        return r.RetentionReport(r.RULE_ID, "R", "dry_run", "", "", 14)

    monkeypatch.setattr(odds_retention_job, "run_odds_retention_once", fake)
    monkeypatch.setattr("gbsv_nfl.telemetry.configure_telemetry", lambda: None)
    monkeypatch.setattr("gbsv_nfl.telemetry.flush_telemetry", lambda: None)
    assert "odds-retention" in batch_job.KINDS
    assert batch_job.main(["odds-retention", "--max-games", "3"]) == 0
    assert seen == [["--max-games", "3"]]


def test_sqlite_remigration_is_refused_once_a_purge_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    import azure.functions as func

    import function_app
    from gbsv_nfl.storage import blob_sync, sql_migration, sql_observations

    box = FakeContainer()
    calls: list[dict[str, Any]] = []

    class Cfg:
        sql_server_name = "test-only-server"
        sql_database_name = "test-only-db"

    class Store:
        def __init__(self, **_: Any) -> None: ...

        def close(self) -> None: ...

    monkeypatch.setattr(function_app, "Settings", Cfg)
    monkeypatch.setattr(sql_observations, "SqlObservationStore", Store)
    monkeypatch.setattr(blob_sync, "open_container", lambda: box)
    def fake_migrate(store: Any, **kw: Any) -> dict[str, bool]:
        calls.append(kw)
        return {"ok": True}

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
    box.blobs[f"{r.MANIFEST_PREFIX}RUN.json"] = b"{}"
    refused = post("action=migrate")
    assert refused.status_code == 409
    assert json.loads(refused.get_body())["error"] == "odds_retention_has_run"
    assert post("action=migrate&dry_run=true").status_code == 200
    assert post("action=migrate&allow_after_retention=true").status_code == 200
    assert len(calls) == 3
