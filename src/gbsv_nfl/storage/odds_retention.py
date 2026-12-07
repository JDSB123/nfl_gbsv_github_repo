"""Archive odds observations of long-finished games to blob, then delete them from Azure SQL.

Why (2026-12-06): ``odds_observations`` held 29.5 of its 32 GB (free-offer cap) and grew
about 0.65 GB a day; full, every odds pull fails and the board and card go stale. The
owner chose archive-and-purge (docs/decisions/ADR_ODDS_RETENTION.md).

Who still reads a game's rows after kickoff (read-path audit, ADR): only post-game closing
(``post_game_enrichment_timer``, games FINAL with kickoff in the last 10 days). Closing
values are then frozen in the ledger. The board, card, readiness and predict paths read
upcoming games only; the refit reads nflverse files, never SQL. So a game whose kickoff is
more than ``RETENTION_DAYS_AFTER_KICKOFF`` days ago is never read from SQL again.

Rules (each one fails closed, keeping the rows):

* Game ids are canonical (``nfl-<uuid5>``, ``canonical/events.py``), so a game's season and
  kickoff come only from the nflverse schedule. Eligible only if the id is in a loaded
  schedule with a timezone-aware kickoff at least ``RETENTION_DAYS_AFTER_KICKOFF`` days before
  ``now``. Ids not in any loaded schedule (or NULL) are kept and reported.
* Lossless archive: every stored column except the derived ones (``game_id`` and the typed
  columns are recomputed from ``observation_json``) is written, ``observation_json``
  byte-for-byte, one gzip JSON line per row, to a new blob per game and run, created with a
  conditional "must not exist" write (never overwritten):
  ``archive/odds_observations/v1/season=<S>/<game_id>/<run_id>.jsonl.gz``.
* The blob is read back and checked (row count, observation-id set, payload sha256) before
  any delete; a mismatch stops that game with nothing deleted.
* Before the first delete of an apply run, a mandatory ``started`` marker is written to the
  manifest prefix (the SQLite re-migration guard reads it); if it cannot be written, nothing
  is deleted.
* Delete only the archived observation ids (1,000 per statement, one commit each, so no table
  lock escalation blocks odds pulls). A row written after the read is never deleted. If a
  chunk fails, the game is reported ``partial`` with the exact rows deleted so far; every
  deleted row is already in the verified archive, and a re-run archives and deletes the rest.
* Dry run is the default: inventory and plan only, no archive, no SQL write.

Every apply run writes a manifest (``archive/odds_observations/v1/manifests/<run_id>.json``),
updated after each game; a failed manifest write fails the run. A dry run writes its plan to
``archive/odds_observations/v1/plans/<run_id>.json``. Both log one ``ODDS_RETENTION:`` line.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

logger = logging.getLogger(__name__)

RULE_ID = "odds_retention_v1_2026_12_06"
RETENTION_DAYS_AFTER_KICKOFF = 14  # post-game closing reads up to 10 days after kickoff
ARCHIVE_PREFIX = "archive/odds_observations/v1/"
MANIFEST_PREFIX = f"{ARCHIVE_PREFIX}manifests/"  # apply runs only (and their started markers)
PLAN_PREFIX = f"{ARCHIVE_PREFIX}plans/"  # dry runs
DELETE_CHUNK = 1000  # SQL Server allows 2100 parameters per statement
# The train job's replica timeout is 180 min and a platform kill leaves no summary. The budget
# is checked only between games, so it is capped, and each game gets a hard deadline after
# which it stops deleting (``partial``, exact counts; a re-run finishes it).
MAX_MINUTES_CAP = 120.0
GAME_GRACE_MINUTES = 40.0  # budget + grace = 160 min from start, inside the 180 min timeout
# Per-statement limit for the per-game read and deletes (not the inventory, which takes ~8 min).
# A normal chunk takes seconds; a stall fails that game instead of hanging the run.
STATEMENT_TIMEOUT_S = 600
FETCH_BATCH = 5000
ARCHIVE_COLUMNS = ("observation_id", "provider_timestamp_date", "created_at", "observation_json")

INVENTORY_SQL = (
    "SELECT game_id, COUNT_BIG(*), MIN(provider_timestamp_date), MAX(provider_timestamp_date) "
    "FROM odds_observations WITH (INDEX(IX_odds_observations_game_date)) GROUP BY game_id"
)
SELECT_GAME_SQL = (
    "SELECT observation_id, provider_timestamp_date, created_at, observation_json "
    "FROM odds_observations WITH (INDEX(IX_odds_observations_game_date)) "
    "WHERE game_id = ? ORDER BY observation_id"
)


class ArchiveContainer(Protocol):
    def download_blob(self, name: str) -> bytes | None: ...

    def upload_blob(self, name: str, data: bytes) -> None: ...

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None: ...


@dataclass(frozen=True, slots=True)
class ScheduledGame:
    season: int
    kickoff_utc: datetime


# seasons -> (game_id -> scheduled game, seasons whose schedule loaded)
ScheduleLoader = Callable[[set[int]], tuple[Mapping[str, ScheduledGame], set[int]]]


@dataclass(frozen=True, slots=True)
class GameInventory:
    game_id: str | None
    rows: int
    first_date: str | None
    last_date: str | None


@dataclass(slots=True)
class GameDecision:
    game_id: str | None
    rows: int
    eligible: bool
    reason: str
    season: int | None = None
    kickoff_utc: str | None = None


@dataclass(slots=True)
class GameResult:
    game_id: str
    status: str = "pending"  # done | partial | failed | empty
    rows_read: int = 0
    archive_blob: str | None = None
    archive_bytes: int = 0
    archive_sha256: str | None = None
    ids_sha256: str | None = None
    verified: bool = False
    rows_deleted: int = 0
    error: str | None = None
    elapsed_s: float = 0.0


@dataclass(slots=True)
class RetentionReport:
    rule_id: str
    run_id: str
    mode: str
    now_utc: str
    cutoff_kickoff_utc: str
    retention_days_after_kickoff: int
    seasons_requested: list[int] = field(default_factory=list)
    seasons_loaded: list[int] = field(default_factory=list)
    games_total: int = 0
    rows_total: int = 0
    games_eligible: int = 0
    rows_eligible: int = 0
    kept_by_reason: dict[str, int] = field(default_factory=dict)
    games_done: int = 0
    rows_archived: int = 0
    rows_deleted: int = 0
    failures: int = 0
    manifest_failures: int = 0
    stopped_by_budget: bool = False
    elapsed_s: float = 0.0
    decisions: list[GameDecision] = field(default_factory=list)
    results: list[GameResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failures == 0 and self.manifest_failures == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        kept = ",".join(f"{k}={v}" for k, v in sorted(self.kept_by_reason.items())) or "none"
        return (
            f"ODDS_RETENTION: mode={self.mode} run={self.run_id} games={self.games_total} "
            f"rows={self.rows_total} eligible_games={self.games_eligible} "
            f"eligible_rows={self.rows_eligible} done_games={self.games_done} "
            f"archived={self.rows_archived} deleted={self.rows_deleted} "
            f"failures={self.failures} manifest_failures={self.manifest_failures} "
            f"budget_stop={self.stopped_by_budget} kept={kept} "
            f"seasons_loaded={','.join(map(str, self.seasons_loaded)) or 'none'} "
            f"elapsed_s={self.elapsed_s:.1f}"
        )


def new_run_id(now_utc: datetime) -> str:
    """Collision-resistant: second resolution plus a random suffix."""
    return f"{now_utc.astimezone(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


def _iso_date(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def _iso_utc(value: Any) -> str | None:
    """``created_at`` is DATETIME2 DEFAULT GETUTCDATE(): naive, but UTC by construction."""
    if value is None:
        return None
    if isinstance(value, datetime):
        aware = value.replace(tzinfo=UTC) if value.utcoffset() is None else value
        return aware.astimezone(UTC).isoformat()
    return str(value)


def read_inventory(conn: Any) -> list[GameInventory]:
    cursor = conn.cursor()
    cursor.execute(INVENTORY_SQL)
    return [
        GameInventory(
            game_id=row[0],
            rows=int(row[1]),
            first_date=_iso_date(row[2]),
            last_date=_iso_date(row[3]),
        )
        for row in cursor.fetchall()
    ]


def seasons_to_load(inventory: Iterable[GameInventory]) -> set[int]:
    """Every NFL season a row's provider date could belong to (season S runs Aug S to Feb S+1)."""
    seasons: set[int] = set()
    for item in inventory:
        for text in (item.first_date, item.last_date):
            if text and len(text) >= 4 and text[:4].isdigit():
                year = int(text[:4])
                seasons.update({year - 1, year})
    return seasons


def decide(
    inventory: Iterable[GameInventory],
    schedule: Mapping[str, ScheduledGame],
    now_utc: datetime,
    *,
    retention_days: int = RETENTION_DAYS_AFTER_KICKOFF,
) -> list[GameDecision]:
    """Eligible only with a scheduled, timezone-aware kickoff older than the retention window."""
    if now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    if retention_days < RETENTION_DAYS_AFTER_KICKOFF:
        raise ValueError(
            f"retention_days must be >= {RETENTION_DAYS_AFTER_KICKOFF} "
            "(post-game closing reads 10 days after kickoff)"
        )
    cutoff = now_utc.astimezone(UTC) - timedelta(days=retention_days)
    out: list[GameDecision] = []
    for item in inventory:
        if item.game_id is None:
            out.append(GameDecision(None, item.rows, False, "null_game_id"))
            continue
        scheduled = schedule.get(item.game_id)
        if scheduled is None:
            out.append(GameDecision(item.game_id, item.rows, False, "not_in_schedule"))
            continue
        if scheduled.kickoff_utc.utcoffset() is None:
            out.append(
                GameDecision(item.game_id, item.rows, False, "naive_kickoff", scheduled.season)
            )
            continue
        kickoff_utc = scheduled.kickoff_utc.astimezone(UTC)
        eligible = kickoff_utc <= cutoff
        out.append(
            GameDecision(
                item.game_id,
                item.rows,
                eligible,
                "kickoff_older_than_retention" if eligible else "within_retention",
                scheduled.season,
                kickoff_utc.isoformat(),
            )
        )
    return out


def archive_blob_name(season: int, game_id: str, run_id: str) -> str:
    return f"{ARCHIVE_PREFIX}season={season}/{game_id}/{run_id}.jsonl.gz"


def _ids_digest(ids: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for oid in sorted(ids):
        digest.update(oid.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _archive_line(row: Sequence[Any]) -> str:
    record = dict(zip(ARCHIVE_COLUMNS, row, strict=True))
    record["provider_timestamp_date"] = _iso_date(record["provider_timestamp_date"])
    record["created_at"] = _iso_utc(record["created_at"])
    if not isinstance(record["observation_id"], str) or not record["observation_id"]:
        raise ValueError("archive row without an observation_id")
    if not isinstance(record["observation_json"], str):
        raise ValueError(f"archive row {record['observation_id']} has no observation_json")
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def verify_archive(payload: bytes, expected_ids: set[str], expected_sha256: str) -> None:
    """Raise unless the downloaded blob is exactly the archive that was written."""
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("archive sha256 mismatch after upload")
    ids: list[str] = []
    for line in gzip.decompress(payload).decode("utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        if set(record) != set(ARCHIVE_COLUMNS):
            raise ValueError("archive line has unexpected columns")
        if not isinstance(record["observation_json"], str):
            raise ValueError("archive line lost observation_json")
        json.loads(record["observation_json"])  # the original payload still parses
        ids.append(record["observation_id"])
    if len(ids) != len(expected_ids) or set(ids) != expected_ids:
        raise ValueError(
            f"archive holds {len(ids)} rows / {len(set(ids))} ids, expected {len(expected_ids)}"
        )


def archive_and_purge_game(
    conn: Any,
    container: ArchiveContainer,
    decision: GameDecision,
    run_id: str,
    *,
    clock: Callable[[], float] = time.monotonic,
    deadline: float | None = None,
) -> GameResult:
    """Archive one game's rows, verify the blob, then delete exactly the archived ids.

    Never raises for a per-game problem: the returned result carries ``status`` and the
    exact ``rows_deleted`` (so a failure after some committed chunks reads ``partial``).
    ``deadline`` (a ``clock`` value) is checked before each delete chunk; past it the game
    stops deleting and reads ``partial`` (or ``failed`` if nothing was deleted yet).
    """
    assert decision.game_id is not None and decision.season is not None
    game_id = decision.game_id
    started = clock()
    result = GameResult(game_id=game_id)
    try:
        cursor = conn.cursor()
        cursor.execute(SELECT_GAME_SQL, (game_id,))
        lines: list[str] = []
        ids: set[str] = set()
        while True:
            batch = cursor.fetchmany(FETCH_BATCH)
            if not batch:
                break
            for row in batch:
                lines.append(_archive_line(row))
                ids.add(str(row[0]))
        result.rows_read = len(lines)
        if len(ids) != len(lines):
            raise ValueError("duplicate observation ids in the SQL read")
        result.ids_sha256 = _ids_digest(ids)
        if not lines:
            result.status = "empty"
            return result
        payload = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), compresslevel=6)
        name = archive_blob_name(decision.season, game_id, run_id)
        # Conditional create: fails if the blob exists, so an archive is never replaced.
        container.upload_blob_with_etag(name, payload, None)
        result.archive_blob = name
        result.archive_bytes = len(payload)
        result.archive_sha256 = hashlib.sha256(payload).hexdigest()
        downloaded = container.download_blob(name)
        if downloaded is None:
            raise ValueError(f"{name} missing right after upload")
        verify_archive(downloaded, ids, result.archive_sha256)
        result.verified = True
        ordered = sorted(ids)
        for start in range(0, len(ordered), DELETE_CHUNK):
            if deadline is not None and clock() > deadline:
                raise TimeoutError("game deadline reached; a re-run archives and deletes the rest")
            chunk = ordered[start : start + DELETE_CHUNK]
            marks = ",".join("?" for _ in chunk)  # placeholders only; values are bound
            cursor.execute(
                f"DELETE FROM odds_observations WHERE game_id = ? AND observation_id IN ({marks})",
                (game_id, *chunk),
            )
            affected = max(int(cursor.rowcount or 0), 0)
            conn.commit()
            result.rows_deleted += affected
        result.status = "done"
    except Exception as error:
        try:
            conn.rollback()
        except Exception:
            logger.warning("rollback failed for %s", game_id, exc_info=True)
        result.error = f"{type(error).__name__}: {error}"
        result.status = "partial" if result.rows_deleted else "failed"
    finally:
        result.elapsed_s = round(clock() - started, 1)
    return result


def _write_json(container: ArchiveContainer, name: str, payload: dict[str, Any]) -> None:
    container.upload_blob(name, json.dumps(payload, indent=2, default=str).encode("utf-8"))


def _write_manifest(container: ArchiveContainer | None, report: RetentionReport) -> bool:
    if container is None:
        return False
    prefix = MANIFEST_PREFIX if report.mode == "apply" else PLAN_PREFIX
    try:
        _write_json(container, f"{prefix}{report.run_id}.json", report.to_dict())
    except Exception:
        logger.error("ODDS_RETENTION_MANIFEST_FAILED run=%s", report.run_id, exc_info=True)
        return False
    return True


def run_retention(
    conn: Any,
    container: ArchiveContainer | None,
    load_schedule: ScheduleLoader,
    *,
    now_utc: datetime,
    run_id: str,
    apply: bool = False,
    max_games: int | None = None,
    max_minutes: float = MAX_MINUTES_CAP,
    statement_timeout_s: int | None = STATEMENT_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
) -> RetentionReport:
    """Plan (default) or apply the retention rule; resumable (a re-run continues).

    In apply mode ``statement_timeout_s`` is set as ``conn.timeout`` (pyodbc query timeout)
    after the inventory, so it bounds each game's read and delete statements only.
    """
    if apply and container is None:
        raise RuntimeError("apply needs the blob container for the archive")
    if not 0 < max_minutes <= MAX_MINUTES_CAP:
        raise ValueError(f"max_minutes must be within (0, {MAX_MINUTES_CAP:g}]")
    started = clock()
    cutoff = now_utc.astimezone(UTC) - timedelta(days=RETENTION_DAYS_AFTER_KICKOFF)
    report = RetentionReport(
        rule_id=RULE_ID,
        run_id=run_id,
        mode="apply" if apply else "dry_run",
        now_utc=now_utc.astimezone(UTC).isoformat(),
        cutoff_kickoff_utc=cutoff.isoformat(),
        retention_days_after_kickoff=RETENTION_DAYS_AFTER_KICKOFF,
    )
    inventory = read_inventory(conn)
    requested = seasons_to_load(inventory)
    schedule, loaded = load_schedule(requested)
    report.seasons_requested = sorted(requested)
    report.seasons_loaded = sorted(loaded)
    decisions = decide(inventory, schedule, now_utc)
    report.decisions = decisions
    report.games_total = len(decisions)
    report.rows_total = sum(d.rows for d in decisions)
    eligible = sorted(
        (d for d in decisions if d.eligible and d.game_id), key=lambda d: d.kickoff_utc or ""
    )
    report.games_eligible = len(eligible)
    report.rows_eligible = sum(d.rows for d in eligible)
    for d in decisions:
        if not d.eligible:
            report.kept_by_reason[d.reason] = report.kept_by_reason.get(d.reason, 0) + 1
    if apply and container is not None and eligible:
        # Mandatory marker before any delete: the re-migration guard keys on it.
        _write_json(
            container,
            f"{MANIFEST_PREFIX}{run_id}.started.json",
            {"rule_id": RULE_ID, "run_id": run_id, "started_utc": report.now_utc},
        )
        if statement_timeout_s is not None:
            conn.timeout = statement_timeout_s
        budget_s = max_minutes * 60.0
        game_deadline = started + (max_minutes + GAME_GRACE_MINUTES) * 60.0
        for index, decision in enumerate(eligible):
            if (max_games is not None and index >= max_games) or clock() - started > budget_s:
                report.stopped_by_budget = True
                break
            result = archive_and_purge_game(
                conn, container, decision, run_id, clock=clock, deadline=game_deadline
            )
            report.results.append(result)
            report.rows_deleted += result.rows_deleted
            if result.status in {"done", "empty"}:
                report.games_done += 1
                report.rows_archived += result.rows_read
                logger.info(
                    "ODDS_RETENTION_GAME game=%s rows=%d deleted=%d bytes=%d elapsed_s=%.1f",
                    result.game_id,
                    result.rows_read,
                    result.rows_deleted,
                    result.archive_bytes,
                    result.elapsed_s,
                )
            else:
                report.failures += 1
                if result.verified:
                    report.rows_archived += result.rows_read
                logger.error(
                    "ODDS_RETENTION_GAME_FAILED game=%s status=%s deleted=%d %s",
                    result.game_id,
                    result.status,
                    result.rows_deleted,
                    result.error,
                )
            report.elapsed_s = round(clock() - started, 1)
            if not _write_manifest(container, report):
                report.manifest_failures += 1
    report.elapsed_s = round(clock() - started, 1)
    if container is not None and not _write_manifest(container, report):
        report.manifest_failures += 1
    return report


def migration_blocked_reason(container: Any) -> str | None:
    """Why a SQLite -> SQL re-migration must not run, or None. Fails closed.

    Any apply run (its ``started`` marker or manifest) means purged rows exist that the frozen
    SQLite snapshot would re-insert; an unreadable state counts as "has run".
    """
    if container is None:
        return "odds_retention_state_unverifiable"
    try:
        client = getattr(container, "_container", None)
        if client is not None and hasattr(client, "list_blobs"):
            found = any(True for _ in client.list_blobs(name_starts_with=MANIFEST_PREFIX))
        else:
            found = any(name.startswith(MANIFEST_PREFIX) for name in container.list_blobs())
    except Exception:
        logger.warning("odds retention state check failed", exc_info=True)
        return "odds_retention_state_unverifiable"
    return "odds_retention_has_run" if found else None
