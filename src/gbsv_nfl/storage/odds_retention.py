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

* Eligible only if the game id is in the nflverse schedule of its season, with a timezone-aware
  kickoff at least ``RETENTION_DAYS_AFTER_KICKOFF`` days before ``now``. Unknown, unparseable
  or NULL game ids are kept and reported.
* Lossless archive: every column of the table except the derived ones (``game_id`` and the
  typed columns are recomputed from ``observation_json``) is written byte-for-byte, one gzip
  JSON line per row, to a new blob per game and run (never overwritten):
  ``archive/odds_observations/v1/season=<S>/<game_id>/<run_id>.jsonl.gz``.
* The blob is read back and checked (row count, observation-id digest, payload sha256)
  before any delete; a mismatch stops that game with nothing deleted.
* Delete only the archived observation ids (chunks, one transaction each), never by game alone,
  so a row written after the read is never deleted unarchived.
* Dry run is the default: inventory and plan only, no blob archive, no SQL write.

Every apply run writes a machine-readable manifest
(``archive/odds_observations/v1/manifests/<run_id>.json``), updated after each game; a dry run
writes its plan to ``archive/odds_observations/v1/plans/<run_id>.json``. Both log one
``ODDS_RETENTION:`` summary line.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

logger = logging.getLogger(__name__)

RULE_ID = "odds_retention_v1_2026_12_06"
RETENTION_DAYS_AFTER_KICKOFF = 14  # post-game closing reads up to 10 days after kickoff
ARCHIVE_PREFIX = "archive/odds_observations/v1/"
MANIFEST_PREFIX = f"{ARCHIVE_PREFIX}manifests/"  # apply runs only
PLAN_PREFIX = f"{ARCHIVE_PREFIX}plans/"  # dry runs
DELETE_CHUNK = 1000  # SQL Server allows 2100 parameters per statement
FETCH_BATCH = 5000
ARCHIVE_COLUMNS = ("observation_id", "provider_timestamp_date", "created_at", "observation_json")
_GAME_ID = re.compile(r"^(\d{4})_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}$")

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
    kickoff_utc: str | None = None


@dataclass(slots=True)
class GameResult:
    game_id: str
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
    games_total: int = 0
    rows_total: int = 0
    games_eligible: int = 0
    rows_eligible: int = 0
    kept_by_reason: dict[str, int] = field(default_factory=dict)
    games_done: int = 0
    rows_archived: int = 0
    rows_deleted: int = 0
    failures: int = 0
    stopped_by_budget: bool = False
    elapsed_s: float = 0.0
    decisions: list[GameDecision] = field(default_factory=list)
    results: list[GameResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        kept = ",".join(f"{k}={v}" for k, v in sorted(self.kept_by_reason.items())) or "none"
        return (
            f"ODDS_RETENTION: mode={self.mode} run={self.run_id} games={self.games_total} "
            f"rows={self.rows_total} eligible_games={self.games_eligible} "
            f"eligible_rows={self.rows_eligible} done_games={self.games_done} "
            f"archived={self.rows_archived} deleted={self.rows_deleted} "
            f"failures={self.failures} budget_stop={self.stopped_by_budget} kept={kept} "
            f"elapsed_s={self.elapsed_s:.1f}"
        )


def season_of(game_id: str | None) -> int | None:
    if not game_id:
        return None
    match = _GAME_ID.match(game_id)
    return int(match.group(1)) if match else None


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def read_inventory(conn: Any) -> list[GameInventory]:
    cursor = conn.cursor()
    cursor.execute(INVENTORY_SQL)
    return [
        GameInventory(
            game_id=row[0], rows=int(row[1]), first_date=_iso(row[2]), last_date=_iso(row[3])
        )
        for row in cursor.fetchall()
    ]


def decide(
    inventory: Iterable[GameInventory],
    kickoffs: Mapping[str, datetime],
    seasons_loaded: Iterable[int],
    now_utc: datetime,
    *,
    retention_days: int = RETENTION_DAYS_AFTER_KICKOFF,
) -> list[GameDecision]:
    """Eligible only with a known, timezone-aware kickoff older than the retention window."""
    if now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    if retention_days < RETENTION_DAYS_AFTER_KICKOFF:
        raise ValueError(
            f"retention_days must be >= {RETENTION_DAYS_AFTER_KICKOFF} "
            "(post-game closing reads 10 days after kickoff)"
        )
    cutoff = now_utc.astimezone(UTC) - timedelta(days=retention_days)
    loaded = set(seasons_loaded)
    out: list[GameDecision] = []
    for item in inventory:
        season = season_of(item.game_id)
        if item.game_id is None:
            out.append(GameDecision(None, item.rows, False, "null_game_id"))
            continue
        if season is None:
            out.append(GameDecision(item.game_id, item.rows, False, "unparseable_game_id"))
            continue
        if season not in loaded:
            out.append(GameDecision(item.game_id, item.rows, False, "schedule_unavailable"))
            continue
        kickoff = kickoffs.get(item.game_id)
        if kickoff is None:
            out.append(GameDecision(item.game_id, item.rows, False, "not_in_schedule"))
            continue
        if kickoff.utcoffset() is None:
            out.append(GameDecision(item.game_id, item.rows, False, "naive_kickoff"))
            continue
        kickoff_utc = kickoff.astimezone(UTC)
        if kickoff_utc > cutoff:
            out.append(
                GameDecision(
                    item.game_id, item.rows, False, "within_retention", kickoff_utc.isoformat()
                )
            )
            continue
        out.append(
            GameDecision(
                item.game_id,
                item.rows,
                True,
                "kickoff_older_than_retention",
                kickoff_utc.isoformat(),
            )
        )
    return out


def archive_blob_name(game_id: str, run_id: str) -> str:
    season = season_of(game_id)
    return f"{ARCHIVE_PREFIX}season={season}/{game_id}/{run_id}.jsonl.gz"


def _ids_digest(ids: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for oid in sorted(ids):
        digest.update(oid.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _archive_line(row: Sequence[Any]) -> str:
    record = dict(zip(ARCHIVE_COLUMNS, row, strict=True))
    record["provider_timestamp_date"] = _iso(record["provider_timestamp_date"])
    record["created_at"] = _iso(record["created_at"])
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
    game_id: str,
    run_id: str,
    *,
    apply: bool,
    clock: Callable[[], float] = time.monotonic,
) -> GameResult:
    """Archive one game's rows, verify the blob, then delete exactly the archived ids."""
    started = clock()
    result = GameResult(game_id=game_id)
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
        raise ValueError(f"{game_id}: duplicate observation ids in SQL read")
    result.ids_sha256 = _ids_digest(ids)
    if not lines or not apply:
        result.elapsed_s = round(clock() - started, 1)
        return result
    payload = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), compresslevel=6)
    name = archive_blob_name(game_id, run_id)
    if container.download_blob(name) is not None:
        raise ValueError(f"{name} already exists; archives are never overwritten")
    container.upload_blob(name, payload)
    result.archive_blob = name
    result.archive_bytes = len(payload)
    result.archive_sha256 = hashlib.sha256(payload).hexdigest()
    downloaded = container.download_blob(name)
    if downloaded is None:
        raise ValueError(f"{name} missing right after upload")
    verify_archive(downloaded, ids, result.archive_sha256)
    result.verified = True
    ordered = sorted(ids)
    deleted = 0
    for start in range(0, len(ordered), DELETE_CHUNK):
        chunk = ordered[start : start + DELETE_CHUNK]
        marks = ",".join("?" for _ in chunk)
        cursor.execute(
            f"DELETE FROM odds_observations WHERE game_id = ? AND observation_id IN ({marks})",
            (game_id, *chunk),
        )
        deleted += max(int(cursor.rowcount or 0), 0)
        conn.commit()
    result.rows_deleted = deleted
    result.elapsed_s = round(clock() - started, 1)
    return result


def _write_manifest(container: ArchiveContainer | None, report: RetentionReport) -> None:
    if container is None:
        return
    prefix = MANIFEST_PREFIX if report.mode == "apply" else PLAN_PREFIX
    try:
        container.upload_blob(
            f"{prefix}{report.run_id}.json",
            json.dumps(report.to_dict(), indent=2, default=str).encode("utf-8"),
        )
    except Exception:
        logger.warning("odds retention manifest write failed", exc_info=True)


KickoffLoader = Callable[[set[int]], tuple[Mapping[str, datetime], set[int]]]


def run_retention(
    conn: Any,
    container: ArchiveContainer | None,
    load_kickoffs: KickoffLoader,
    *,
    now_utc: datetime,
    run_id: str,
    apply: bool = False,
    max_games: int | None = None,
    max_minutes: float = 150.0,
    clock: Callable[[], float] = time.monotonic,
) -> RetentionReport:
    """Plan (default) or apply the retention rule; resumable (a re-run continues)."""
    if apply and container is None:
        raise RuntimeError("apply needs the blob container for the archive")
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
    seasons = {s for s in (season_of(item.game_id) for item in inventory) if s is not None}
    kickoffs, seasons_loaded = load_kickoffs(seasons)
    decisions = decide(inventory, kickoffs, seasons_loaded, now_utc)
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
    if apply and container is not None:
        budget_s = max_minutes * 60.0
        for index, decision in enumerate(eligible):
            if max_games is not None and index >= max_games:
                report.stopped_by_budget = True
                break
            if clock() - started > budget_s:
                report.stopped_by_budget = True
                break
            assert decision.game_id is not None
            try:
                result = archive_and_purge_game(
                    conn, container, decision.game_id, run_id, apply=True, clock=clock
                )
            except Exception as error:
                conn.rollback()
                result = GameResult(
                    game_id=decision.game_id, error=f"{type(error).__name__}: {error}"
                )
                report.failures += 1
                logger.error(
                    "ODDS_RETENTION_GAME_FAILED game=%s %s", decision.game_id, result.error
                )
            else:
                report.games_done += 1
                report.rows_archived += result.rows_read
                report.rows_deleted += result.rows_deleted
                logger.info(
                    "ODDS_RETENTION_GAME game=%s rows=%d deleted=%d bytes=%d elapsed_s=%.1f",
                    result.game_id,
                    result.rows_read,
                    result.rows_deleted,
                    result.archive_bytes,
                    result.elapsed_s,
                )
            report.results.append(result)
            report.elapsed_s = round(clock() - started, 1)
            _write_manifest(container, report)
    report.elapsed_s = round(clock() - started, 1)
    _write_manifest(container, report)
    return report


def retention_has_run(container: Any) -> bool:
    """True once any apply manifest exists (guards the SQLite re-migration)."""
    client = getattr(container, "_container", None)
    if client is not None and hasattr(client, "list_blobs"):
        return any(True for _ in client.list_blobs(name_starts_with=MANIFEST_PREFIX))
    return any(name.startswith(MANIFEST_PREFIX) for name in container.list_blobs())
