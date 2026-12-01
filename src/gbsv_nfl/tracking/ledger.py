"""Paper-trading ledger: append-only bet records with closing lines and grading.

Production storage uses blob-backed SQLite with lock-protected merge-append pattern:
1. Acquire distributed lock on tracking/bet_ledger.lock
2. Download existing tracking/bet_ledger.sqlite3 from blob
3. Merge new records into local SQLite (idempotent via bet_id)
4. Upload merged ledger back to blob
5. Release lock

Local dev uses local SQLite without blob sync.
"""

import hashlib
import json
import logging
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.markets import Market, Segment

logger = logging.getLogger(__name__)
CLV_METHOD = "same_book_two_sided_v2"
LEGACY_SIDE_SOURCE = "legacy_quote_match"
GRADING_METHOD = "selected_side_v2"


@dataclass(frozen=True, slots=True)
class BetRecord:
    """Single paper-trade bet record with publish-time and post-event data."""

    bet_id: str
    game_id: str
    season: int
    week: int | None
    home_team_id: str
    away_team_id: str
    kickoff_utc: datetime
    segment: str
    market: str
    published_at_utc: datetime
    model_probability: float | None
    model_family: str | None
    bookmaker: str
    line: float | None
    american_price: int | None
    implied_probability_book: float | None
    edge: float | None
    stake_policy: str
    stake_amount: float | None
    stake_type: str
    block_reason: str | None
    closing_bookmaker: str | None = None
    closing_line: float | None = None
    closing_american_price: int | None = None
    closing_implied_probability: float | None = None
    closing_timestamp_utc: datetime | None = None
    result: str | None = None
    result_home_score: int | None = None
    result_away_score: int | None = None
    result_segment_home: int | None = None
    result_segment_away: int | None = None
    graded_at_utc: datetime | None = None
    clv_points: float | None = None
    clv_probability: float | None = None
    won: bool | None = None
    roi: float | None = None
    selection_side: str | None = None
    opening_no_vig_probability: float | None = None
    closing_no_vig_probability: float | None = None
    clv_method: str | None = None
    grading_method: str | None = None
    quote_timestamp_utc: datetime | None = None
    quote_provider: str | None = None
    quote_provider_event_id: str | None = None
    quote_observation_id: str | None = None
    quote_raw_payload_ref: str | None = None
    closing_source: str | None = None
    # "recorded" (published with the cell) or "legacy_quote_match" (reconstructed from the
    # book's own pre-publication quote that matches the stored line and price).
    selection_side_source: str | None = None
    # The board's fire for this cell at entry (``model_health.fire_block`` shape; ``{}`` when
    # the board published no fire block). ``None``: written before fires were recorded.
    entry_fire: dict[str, Any] | None = None
    # Set when the entry replaced an unpriced first publication (``upgrade_unpriced_entry``):
    # when the cell was first seen without a price. The unpriced record is kept as data.
    unpriced_first_seen_at_utc: datetime | None = None
    unpriced_first_record: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "bet_id": self.bet_id,
            "game_id": self.game_id,
            "season": self.season,
            "week": self.week,
            "home_team_id": self.home_team_id,
            "away_team_id": self.away_team_id,
            "kickoff_utc": self.kickoff_utc.isoformat() if self.kickoff_utc else None,
            "segment": self.segment,
            "market": self.market,
            "published_at_utc": self.published_at_utc.isoformat(),
            "model_probability": self.model_probability,
            "model_family": self.model_family,
            "bookmaker": self.bookmaker,
            "line": self.line,
            "american_price": self.american_price,
            "implied_probability_book": self.implied_probability_book,
            "edge": self.edge,
            "stake_policy": self.stake_policy,
            "stake_amount": self.stake_amount,
            "stake_type": self.stake_type,
            "block_reason": self.block_reason,
            "closing_bookmaker": self.closing_bookmaker,
            "closing_line": self.closing_line,
            "closing_american_price": self.closing_american_price,
            "closing_implied_probability": self.closing_implied_probability,
            "closing_timestamp_utc": (
                self.closing_timestamp_utc.isoformat() if self.closing_timestamp_utc else None
            ),
            "result": self.result,
            "result_home_score": self.result_home_score,
            "result_away_score": self.result_away_score,
            "result_segment_home": self.result_segment_home,
            "result_segment_away": self.result_segment_away,
            "graded_at_utc": self.graded_at_utc.isoformat() if self.graded_at_utc else None,
            "clv_points": self.clv_points,
            "clv_probability": self.clv_probability,
            "won": self.won,
            "roi": self.roi,
            "selection_side": self.selection_side,
            "selection_side_source": self.selection_side_source,
            "entry_fire": self.entry_fire,
            "unpriced_first_seen_at_utc": (
                self.unpriced_first_seen_at_utc.isoformat()
                if self.unpriced_first_seen_at_utc
                else None
            ),
            "unpriced_first_record": self.unpriced_first_record,
            "opening_no_vig_probability": self.opening_no_vig_probability,
            "closing_no_vig_probability": self.closing_no_vig_probability,
            "closing_source": self.closing_source,
            "clv_method": self.clv_method,
            "grading_method": self.grading_method,
            "quote_timestamp_utc": self.quote_timestamp_utc.isoformat()
            if self.quote_timestamp_utc
            else None,
            "quote_provider": self.quote_provider,
            "quote_provider_event_id": self.quote_provider_event_id,
            "quote_observation_id": self.quote_observation_id,
            "quote_raw_payload_ref": self.quote_raw_payload_ref,
            "clv_unavailable_reason": (
                "selection side was not recorded; legacy CLV requires source reconstruction"
                if self.selection_side is None
                else "no validated same-book closing snapshot"
                if self.clv_method != CLV_METHOD
                else "no comparable two-sided opening and closing probabilities at the same line"
                if self.clv_probability is None
                else None
            ),
            "grading_unavailable_reason": (
                "selection side was not recorded; legacy result requires source reconstruction"
                if self.selection_side is None
                else "result has not been graded under the selected-side rule"
                if self.grading_method != GRADING_METHOD
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BetRecord":
        """Load from dictionary."""
        kickoff_raw = data.get("kickoff_utc")
        kickoff_utc = datetime.fromisoformat(kickoff_raw) if kickoff_raw else datetime(1970, 1, 1)
        return cls(
            bet_id=data["bet_id"],
            game_id=data["game_id"],
            season=data["season"],
            week=data.get("week"),
            home_team_id=data["home_team_id"],
            away_team_id=data["away_team_id"],
            kickoff_utc=kickoff_utc,
            segment=data["segment"],
            market=data["market"],
            published_at_utc=datetime.fromisoformat(data["published_at_utc"]),
            model_probability=data.get("model_probability"),
            model_family=data.get("model_family"),
            bookmaker=data["bookmaker"],
            line=data.get("line"),
            american_price=data.get("american_price"),
            implied_probability_book=data.get("implied_probability_book"),
            edge=data.get("edge"),
            stake_policy=data["stake_policy"],
            stake_amount=data.get("stake_amount"),
            stake_type=data.get("stake_type", "paper"),
            block_reason=data.get("block_reason"),
            closing_bookmaker=data.get("closing_bookmaker"),
            closing_line=data.get("closing_line"),
            closing_american_price=data.get("closing_american_price"),
            closing_implied_probability=data.get("closing_implied_probability"),
            closing_timestamp_utc=(
                datetime.fromisoformat(data["closing_timestamp_utc"])
                if data.get("closing_timestamp_utc")
                else None
            ),
            result=data.get("result"),
            result_home_score=data.get("result_home_score"),
            result_away_score=data.get("result_away_score"),
            result_segment_home=data.get("result_segment_home"),
            result_segment_away=data.get("result_segment_away"),
            graded_at_utc=(
                datetime.fromisoformat(data["graded_at_utc"]) if data.get("graded_at_utc") else None
            ),
            clv_points=data.get("clv_points"),
            clv_probability=data.get("clv_probability"),
            won=data.get("won"),
            roi=data.get("roi"),
            selection_side=data.get("selection_side"),
            selection_side_source=data.get("selection_side_source"),
            entry_fire=data.get("entry_fire"),
            unpriced_first_seen_at_utc=(
                datetime.fromisoformat(data["unpriced_first_seen_at_utc"])
                if data.get("unpriced_first_seen_at_utc")
                else None
            ),
            unpriced_first_record=data.get("unpriced_first_record"),
            opening_no_vig_probability=data.get("opening_no_vig_probability"),
            closing_no_vig_probability=data.get("closing_no_vig_probability"),
            closing_source=data.get("closing_source"),
            clv_method=data.get("clv_method"),
            grading_method=data.get("grading_method"),
            quote_timestamp_utc=(
                datetime.fromisoformat(data["quote_timestamp_utc"])
                if data.get("quote_timestamp_utc")
                else None
            ),
            quote_provider=data.get("quote_provider"),
            quote_provider_event_id=data.get("quote_provider_event_id"),
            quote_observation_id=data.get("quote_observation_id"),
            quote_raw_payload_ref=data.get("quote_raw_payload_ref"),
        )


def generate_bet_id(
    game_id: str,
    segment: str,
    market: str,
    published_at_utc: datetime,
    bookmaker: str,
) -> str:
    """One frozen entry per game/segment/market, independent of later publish time/book.

    Publish time and book remain accepted for call compatibility. Repeated board
    publication can supply a comparable provisional close, not another entry. The one
    exception: an entry first published without a price is replaced by the first priced
    pre-kickoff publication (``upgrade_unpriced_entry``), keeping the unpriced record.
    """
    del published_at_utc, bookmaker
    payload = f"{game_id}:{segment}:{market}"
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class ClvSummary:
    """Summary CLV and ROI statistics for a set of bets."""

    total_bets: int
    bets_with_closing: int
    bets_graded: int
    mean_clv_points: float | None
    mean_clv_probability: float | None
    beat_close_count: int
    beat_close_rate: float | None
    won_count: int
    lost_count: int
    push_count: int
    void_count: int
    win_rate: float | None
    roi: float | None
    total_staked: float
    total_profit: float


class BetRecordStore:
    """Append-only storage for paper-trade bet records.

    Production: Blob-backed SQLite with lock-protected merge-append.
    Local dev: Local SQLite without blob sync.
    """

    LEDGER_BLOB = "tracking/bet_ledger.sqlite3"
    LOCK_BLOB = "locks/tracking-ledger.lock"

    def __init__(self, root: Path) -> None:
        self.root = root
        self.local_path = root / "tracking" / "bet_ledger.sqlite3"
        # Set inside batch() (or a single blob update): the downloaded working copy
        # that reads and updates use instead of local_path.
        self._session_path: Path | None = None
        self._session_dirty = False

    def _db_path(self) -> Path:
        return self._session_path if self._session_path is not None else self.local_path

    def _discard_read_copy(self, path: Path) -> None:
        if path not in (self.local_path, self._session_path):
            path.unlink(missing_ok=True)

    @contextmanager
    def batch(self) -> Iterator["BetRecordStore"]:
        """Hold the ledger lock and one downloaded copy for many reads/updates.

        Downloads the blob ledger once, applies every update_closing/update_result
        and for_game read to that copy, and uploads once on exit (only if something
        changed). Without blob storage this is a no-op over the local ledger.
        """
        if self._session_path is not None or not self._blob_configured():
            yield self
            return
        clients = self._get_blob_clients()
        if clients is None:
            yield self
            return
        from gbsv_nfl.concurrency.locks import DistributedLock

        blob_service, container_name = clients
        lock_blob_client = blob_service.get_blob_client(container_name, self.LOCK_BLOB)
        ledger_blob_client = blob_service.get_blob_client(container_name, self.LEDGER_BLOB)
        lock = DistributedLock(lock_blob_client, "tracking-ledger", duration_seconds=60)
        lock.acquire(wait=True, wait_timeout_seconds=30)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite3") as tmp_file:
            tmp_path = Path(tmp_file.name)
        try:
            tmp_path.write_bytes(ledger_blob_client.download_blob().readall())
            self._session_path, self._session_dirty = tmp_path, False
            yield self
            if self._session_dirty:
                ledger_blob_client.upload_blob(tmp_path.read_bytes(), overwrite=True)
                logger.info("Uploaded ledger to blob after batch update")
        finally:
            self._session_path, self._session_dirty = None, False
            tmp_path.unlink(missing_ok=True)
            lock.release()

    def blob_configured(self) -> bool:
        """Whether reads and writes go to the blob ledger rather than the local file."""
        return self._blob_configured()

    def read_records_strict(self, season: int | None = None) -> tuple[tuple[BetRecord, ...], str]:
        """Read-only ledger read for reports: never falls back, never initializes.

        Unlike :meth:`all`, a blob that is missing raises ``FileNotFoundError`` and any
        other blob failure (clients, download) propagates, instead of silently reading or
        creating the local SQLite file. The copy is opened read-only and the schema is
        not created, so a file without ``bet_records`` raises too. Returns
        ``(records, source)`` where ``source`` names where the records came from.
        """
        tmp_path: Path | None = None
        if self._blob_configured():
            clients = self._get_blob_clients()
            if clients is None:
                raise RuntimeError("blob storage is configured but its clients failed to start")
            from azure.core.exceptions import ResourceNotFoundError

            blob_service, container_name = clients
            client = blob_service.get_blob_client(container_name, self.LEDGER_BLOB)
            try:
                data = client.download_blob().readall()
            except ResourceNotFoundError as error:
                raise FileNotFoundError(f"no bet ledger blob {self.LEDGER_BLOB}") from error
            with tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite3") as tmp_file:
                tmp_path = Path(tmp_file.name)
            tmp_path.write_bytes(data)
            path, source = tmp_path, f"blob:{self.LEDGER_BLOB}"
        elif self.local_path.exists():
            path, source = self.local_path, str(self.local_path)
        else:
            raise FileNotFoundError(f"no bet ledger at {self.local_path} and no blob configured")
        try:
            connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                if season is None:
                    rows = connection.execute(
                        "SELECT record_json FROM bet_records ORDER BY published_date, bet_id"
                    ).fetchall()
                else:
                    rows = connection.execute(
                        "SELECT record_json FROM bet_records WHERE season = ? "
                        "ORDER BY published_date, bet_id",
                        (season,),
                    ).fetchall()
            finally:
                connection.close()
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return tuple(BetRecord.from_dict(json.loads(row[0])) for row in rows), source

    def _blob_configured(self) -> bool:
        """Check if blob storage is configured."""
        account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112
        container = os.environ.get("GBSV_NFL_BLOB_CONTAINER", "").strip()
        return bool(account and container)

    def _get_blob_clients(self) -> tuple[Any, Any] | None:
        """Get blob service and container clients."""
        if not self._blob_configured():
            return None
        try:
            from azure.identity import DefaultAzureCredential
            from azure.storage.blob import BlobServiceClient

            account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112
            container_name = os.environ.get("GBSV_NFL_BLOB_CONTAINER", "").strip()
            client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112

            credential = (
                DefaultAzureCredential(managed_identity_client_id=client_id)
                if client_id
                else DefaultAzureCredential()
            )
            blob_service = BlobServiceClient(
                account_url=f"https://{account}.blob.core.windows.net",
                credential=credential,
            )
            return blob_service, container_name
        except Exception as error:
            logger.warning("Failed to initialize blob clients: %s", error)
            return None

    def persist(self, records: tuple[BetRecord, ...]) -> tuple[int, int]:
        """Persist bet records with blob-backed lock-protected merge.

        Returns (inserted, duplicate) counts.
        """
        if not self._blob_configured():
            return self._persist_local(records)
        return self._persist_blob(records)

    def _persist_local(self, records: tuple[BetRecord, ...]) -> tuple[int, int]:
        """Local-only persist without blob sync."""
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.local_path)
        try:
            self._initialize(connection)
            inserted_count = 0
            for record in records:
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO bet_records "
                    "(bet_id, game_id, season, published_date, record_json) VALUES (?, ?, ?, ?, ?)",
                    (
                        record.bet_id,
                        record.game_id,
                        record.season,
                        record.published_at_utc.date().isoformat(),
                        json.dumps(record.to_dict()),
                    ),
                )
                inserted_count += cursor.rowcount
                if cursor.rowcount == 0 and not upgrade_unpriced_entry(connection, record):
                    _refresh_board_close(connection, record)
            connection.commit()
        finally:
            connection.close()
        return inserted_count, len(records) - inserted_count

    def _persist_blob(self, records: tuple[BetRecord, ...]) -> tuple[int, int]:
        """Blob-backed persist with distributed lock."""
        from gbsv_nfl.concurrency.locks import DistributedLock

        clients = self._get_blob_clients()
        if clients is None:
            return self._persist_local(records)

        blob_service, container_name = clients
        lock_blob_client = blob_service.get_blob_client(container_name, self.LOCK_BLOB)
        ledger_blob_client = blob_service.get_blob_client(container_name, self.LEDGER_BLOB)

        lock = DistributedLock(lock_blob_client, "tracking-ledger", duration_seconds=60)
        lock.acquire(wait=True, wait_timeout_seconds=30)

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite3") as tmp_file:
                tmp_path = Path(tmp_file.name)

            try:
                existing_data = ledger_blob_client.download_blob().readall()
                tmp_path.write_bytes(existing_data)
                logger.info("Downloaded existing ledger from blob (%d bytes)", len(existing_data))
            except Exception:
                logger.info("No existing ledger in blob; starting fresh")

            connection = sqlite3.connect(tmp_path)
            try:
                self._initialize(connection)
                inserted_count = 0
                for record in records:
                    cursor = connection.execute(
                        "INSERT OR IGNORE INTO bet_records "
                        "(bet_id, game_id, season, published_date, record_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            record.bet_id,
                            record.game_id,
                            record.season,
                            record.published_at_utc.date().isoformat(),
                            json.dumps(record.to_dict()),
                        ),
                    )
                    inserted_count += cursor.rowcount
                    if cursor.rowcount == 0 and not upgrade_unpriced_entry(connection, record):
                        _refresh_board_close(connection, record)
                connection.commit()
            finally:
                connection.close()

            merged_data = tmp_path.read_bytes()
            ledger_blob_client.upload_blob(merged_data, overwrite=True)
            logger.info("Uploaded merged ledger to blob (%d bytes)", len(merged_data))

            tmp_path.unlink()
            return inserted_count, len(records) - inserted_count

        finally:
            lock.release()

    def recover_selection_side(self, bet_id: str, side: str) -> bool:
        """Persist a reconstructed side on a legacy record that never recorded one.

        Only fills a missing side; a recorded side is never overwritten. Runs against the
        batch session copy when one is open (post-game enrichment), otherwise opens one.
        """
        with self.batch():
            db_path = self._db_path()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(db_path)
            try:
                self._initialize(connection)
                row = connection.execute(
                    "SELECT record_json FROM bet_records WHERE bet_id = ?", (bet_id,)
                ).fetchone()
                if not row:
                    return False
                record = BetRecord.from_dict(json.loads(row[0]))
                expected = (
                    {"home", "away"}
                    if record.market in {"spread", "moneyline"}
                    else {"over", "under"}
                )
                if record.selection_side is not None or side not in expected:
                    return False
                updated = replace(
                    record, selection_side=side, selection_side_source=LEGACY_SIDE_SOURCE
                )
                connection.execute(
                    "UPDATE bet_records SET record_json = ? WHERE bet_id = ?",
                    (json.dumps(updated.to_dict()), bet_id),
                )
                connection.commit()
                self._session_dirty = True
                return True
            finally:
                connection.close()

    def update_closing(
        self,
        bet_id: str,
        *,
        closing_bookmaker: str,
        closing_line: float | None,
        closing_american_price: int | None,
        closing_implied_probability: float | None,
        closing_timestamp_utc: datetime,
        closing_selection_side: str | None = None,
        closing_no_vig_probability: float | None = None,
    ) -> bool:
        """Update closing line for a bet record; returns True if updated."""
        if self._session_path is not None or not self._blob_configured():
            return self._update_closing_local(
                bet_id,
                closing_bookmaker=closing_bookmaker,
                closing_line=closing_line,
                closing_american_price=closing_american_price,
                closing_implied_probability=closing_implied_probability,
                closing_timestamp_utc=closing_timestamp_utc,
                closing_selection_side=closing_selection_side,
                closing_no_vig_probability=closing_no_vig_probability,
            )
        return self._update_closing_blob(
            bet_id,
            closing_bookmaker=closing_bookmaker,
            closing_line=closing_line,
            closing_american_price=closing_american_price,
            closing_implied_probability=closing_implied_probability,
            closing_timestamp_utc=closing_timestamp_utc,
            closing_selection_side=closing_selection_side,
            closing_no_vig_probability=closing_no_vig_probability,
        )

    def _update_closing_local(
        self,
        bet_id: str,
        *,
        closing_bookmaker: str,
        closing_line: float | None,
        closing_american_price: int | None,
        closing_implied_probability: float | None,
        closing_timestamp_utc: datetime,
        closing_selection_side: str | None = None,
        closing_no_vig_probability: float | None = None,
    ) -> bool:
        """Local-only update without blob sync."""
        db_path = self._db_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(db_path)
        try:
            self._initialize(connection)
            row = connection.execute(
                "SELECT record_json FROM bet_records WHERE bet_id = ?", (bet_id,)
            ).fetchone()
            if not row:
                return False
            record = BetRecord.from_dict(json.loads(row[0]))
            side = record.selection_side
            expected = (
                {"home", "away"} if record.market in {"spread", "moneyline"} else {"over", "under"}
            )
            if (
                side not in expected
                or closing_selection_side != side
                or closing_bookmaker != record.bookmaker
                or closing_timestamp_utc <= record.published_at_utc
                or closing_timestamp_utc >= record.kickoff_utc
            ):
                return False
            clv_points, clv_probability = clv(record, closing_line, closing_no_vig_probability)

            updated = replace(
                record,
                closing_bookmaker=closing_bookmaker,
                closing_line=closing_line,
                closing_american_price=closing_american_price,
                closing_implied_probability=closing_implied_probability,
                closing_timestamp_utc=closing_timestamp_utc,
                closing_no_vig_probability=closing_no_vig_probability,
                clv_points=clv_points,
                clv_probability=clv_probability,
                clv_method=CLV_METHOD,
                closing_source="observations",
            )
            connection.execute(
                "UPDATE bet_records SET record_json = ? WHERE bet_id = ?",
                (json.dumps(updated.to_dict()), bet_id),
            )
            connection.commit()
            self._session_dirty = True
            return True
        finally:
            connection.close()

    def _update_closing_blob(
        self,
        bet_id: str,
        *,
        closing_bookmaker: str,
        closing_line: float | None,
        closing_american_price: int | None,
        closing_implied_probability: float | None,
        closing_timestamp_utc: datetime,
        closing_selection_side: str | None = None,
        closing_no_vig_probability: float | None = None,
    ) -> bool:
        """Blob-backed update with distributed lock."""
        from gbsv_nfl.concurrency.locks import DistributedLock

        clients = self._get_blob_clients()
        if clients is None:
            return self._update_closing_local(
                bet_id,
                closing_bookmaker=closing_bookmaker,
                closing_line=closing_line,
                closing_american_price=closing_american_price,
                closing_implied_probability=closing_implied_probability,
                closing_timestamp_utc=closing_timestamp_utc,
                closing_selection_side=closing_selection_side,
                closing_no_vig_probability=closing_no_vig_probability,
            )

        blob_service, container_name = clients
        lock_blob_client = blob_service.get_blob_client(container_name, self.LOCK_BLOB)
        ledger_blob_client = blob_service.get_blob_client(container_name, self.LEDGER_BLOB)

        lock = DistributedLock(lock_blob_client, "tracking-ledger", duration_seconds=60)
        lock.acquire(wait=True, wait_timeout_seconds=30)

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite3") as tmp_file:
                tmp_path = Path(tmp_file.name)

            try:
                existing_data = ledger_blob_client.download_blob().readall()
                tmp_path.write_bytes(existing_data)
            except Exception:
                logger.warning("No existing ledger in blob for closing update")
                return False

            # Update the downloaded copy (the old code updated local_path, so the
            # upload re-sent the unchanged blob and closing lines never persisted).
            self._session_path = tmp_path
            try:
                result = self._update_closing_local(
                    bet_id,
                    closing_bookmaker=closing_bookmaker,
                    closing_line=closing_line,
                    closing_american_price=closing_american_price,
                    closing_implied_probability=closing_implied_probability,
                    closing_timestamp_utc=closing_timestamp_utc,
                    closing_selection_side=closing_selection_side,
                    closing_no_vig_probability=closing_no_vig_probability,
                )
            finally:
                self._session_path, self._session_dirty = None, False

            if result:
                merged_data = tmp_path.read_bytes()
                ledger_blob_client.upload_blob(merged_data, overwrite=True)
                logger.info("Uploaded updated ledger to blob after closing update")

            tmp_path.unlink()
            return result

        finally:
            lock.release()

    def update_result(
        self,
        bet_id: str,
        *,
        result: str,
        result_home_score: int | None,
        result_away_score: int | None,
        result_segment_home: int | None,
        result_segment_away: int | None,
        won: bool | None,
        graded_at_utc: datetime,
    ) -> bool:
        """Update result for a bet record; returns True if updated."""
        if self._session_path is not None or not self._blob_configured():
            return self._update_result_local(
                bet_id,
                result=result,
                result_home_score=result_home_score,
                result_away_score=result_away_score,
                result_segment_home=result_segment_home,
                result_segment_away=result_segment_away,
                won=won,
                graded_at_utc=graded_at_utc,
            )
        return self._update_result_blob(
            bet_id,
            result=result,
            result_home_score=result_home_score,
            result_away_score=result_away_score,
            result_segment_home=result_segment_home,
            result_segment_away=result_segment_away,
            won=won,
            graded_at_utc=graded_at_utc,
        )

    def _update_result_local(
        self,
        bet_id: str,
        *,
        result: str,
        result_home_score: int | None,
        result_away_score: int | None,
        result_segment_home: int | None,
        result_segment_away: int | None,
        won: bool | None,
        graded_at_utc: datetime,
    ) -> bool:
        """Local-only result update without blob sync."""
        db_path = self._db_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(db_path)
        try:
            self._initialize(connection)
            row = connection.execute(
                "SELECT record_json FROM bet_records WHERE bet_id = ?", (bet_id,)
            ).fetchone()
            if not row:
                return False
            record = BetRecord.from_dict(json.loads(row[0]))
            roi = None
            if won is not None and record.stake_amount is not None and record.stake_amount > 0:
                if won:
                    if record.american_price is not None:
                        if record.american_price > 0:
                            payout = record.stake_amount * (record.american_price / 100)
                        else:
                            payout = record.stake_amount * (100 / abs(record.american_price))
                        roi = payout / record.stake_amount
                else:
                    roi = -1.0

            updated = replace(
                record,
                result=result,
                result_home_score=result_home_score,
                result_away_score=result_away_score,
                result_segment_home=result_segment_home,
                result_segment_away=result_segment_away,
                graded_at_utc=graded_at_utc,
                won=won,
                roi=roi,
                grading_method=GRADING_METHOD if record.selection_side is not None else None,
            )
            connection.execute(
                "UPDATE bet_records SET record_json = ? WHERE bet_id = ?",
                (json.dumps(updated.to_dict()), bet_id),
            )
            connection.commit()
            self._session_dirty = True
            return True
        finally:
            connection.close()

    def _get_read_connection(self) -> tuple[sqlite3.Connection, Path]:
        """Get a read connection, downloading from blob if configured."""
        if self._session_path is not None:
            return sqlite3.connect(self._session_path), self._session_path
        if not self._blob_configured():
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            return sqlite3.connect(self.local_path), self.local_path

        clients = self._get_blob_clients()
        if clients is None:
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            return sqlite3.connect(self.local_path), self.local_path

        blob_service, container_name = clients
        ledger_blob_client = blob_service.get_blob_client(container_name, self.LEDGER_BLOB)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite3") as tmp_file:
            tmp_path = Path(tmp_file.name)

        try:
            existing_data = ledger_blob_client.download_blob().readall()
            tmp_path.write_bytes(existing_data)
            return sqlite3.connect(tmp_path), tmp_path
        except Exception as error:
            logger.warning("Failed to download ledger from blob: %s", error)
            tmp_path.unlink(missing_ok=True)
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            return sqlite3.connect(self.local_path), self.local_path

    def all(self) -> tuple[BetRecord, ...]:
        """Return all bet records."""
        connection, tmp_path = self._get_read_connection()
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT record_json FROM bet_records ORDER BY published_date, bet_id"
            ).fetchall()
        finally:
            connection.close()
            self._discard_read_copy(tmp_path)
        return tuple(BetRecord.from_dict(json.loads(row[0])) for row in rows)

    def for_season(self, season: int) -> tuple[BetRecord, ...]:
        """Return bet records for a specific season."""
        connection, tmp_path = self._get_read_connection()
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT record_json FROM bet_records WHERE season = ? "
                "ORDER BY published_date, bet_id",
                (season,),
            ).fetchall()
        finally:
            connection.close()
            self._discard_read_copy(tmp_path)
        return tuple(BetRecord.from_dict(json.loads(row[0])) for row in rows)

    def for_game(self, game_id: str) -> tuple[BetRecord, ...]:
        """Return bet records for a specific game."""
        connection, tmp_path = self._get_read_connection()
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT record_json FROM bet_records WHERE game_id = ? "
                "ORDER BY published_date, bet_id",
                (game_id,),
            ).fetchall()
        finally:
            connection.close()
            self._discard_read_copy(tmp_path)
        return tuple(BetRecord.from_dict(json.loads(row[0])) for row in rows)

    def for_segment_market(self, segment: Segment, market: Market) -> tuple[BetRecord, ...]:
        """Return bet records for a specific segment-market combination."""
        connection, tmp_path = self._get_read_connection()
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT record_json FROM bet_records WHERE record_json LIKE ? "
                "ORDER BY published_date, bet_id",
                (f'%"segment": "{segment.value}"%',),
            ).fetchall()
        finally:
            connection.close()
            self._discard_read_copy(tmp_path)
        records = tuple(BetRecord.from_dict(json.loads(row[0])) for row in rows)
        return tuple(r for r in records if r.segment == segment.value and r.market == market.value)

    def _update_result_blob(
        self,
        bet_id: str,
        *,
        result: str,
        result_home_score: int | None,
        result_away_score: int | None,
        result_segment_home: int | None,
        result_segment_away: int | None,
        won: bool | None,
        graded_at_utc: datetime,
    ) -> bool:
        """Blob-backed result update with distributed lock."""
        from gbsv_nfl.concurrency.locks import DistributedLock

        clients = self._get_blob_clients()
        if clients is None:
            return self._update_result_local(
                bet_id,
                result=result,
                result_home_score=result_home_score,
                result_away_score=result_away_score,
                result_segment_home=result_segment_home,
                result_segment_away=result_segment_away,
                won=won,
                graded_at_utc=graded_at_utc,
            )

        blob_service, container_name = clients
        lock_blob_client = blob_service.get_blob_client(container_name, self.LOCK_BLOB)
        ledger_blob_client = blob_service.get_blob_client(container_name, self.LEDGER_BLOB)

        lock = DistributedLock(lock_blob_client, "tracking-ledger", duration_seconds=60)
        lock.acquire(wait=True, wait_timeout_seconds=30)

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite3") as tmp_file:
                tmp_path = Path(tmp_file.name)

            try:
                existing_data = ledger_blob_client.download_blob().readall()
                tmp_path.write_bytes(existing_data)
            except Exception:
                logger.warning("No existing ledger in blob for result update")
                return False

            self._session_path = tmp_path
            try:
                update_result = self._update_result_local(
                    bet_id,
                    result=result,
                    result_home_score=result_home_score,
                    result_away_score=result_away_score,
                    result_segment_home=result_segment_home,
                    result_segment_away=result_segment_away,
                    won=won,
                    graded_at_utc=graded_at_utc,
                )
            finally:
                self._session_path, self._session_dirty = None, False

            if update_result:
                merged_data = tmp_path.read_bytes()
                ledger_blob_client.upload_blob(merged_data, overwrite=True)
                logger.info("Uploaded updated ledger to blob after result update")

            tmp_path.unlink()
            return update_result

        finally:
            lock.release()

    @staticmethod
    def _initialize(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS bet_records ("
            "bet_id TEXT PRIMARY KEY, "
            "game_id TEXT NOT NULL, "
            "season INTEGER NOT NULL, "
            "published_date TEXT NOT NULL, "
            "record_json TEXT NOT NULL)"
        )
        connection.execute("CREATE INDEX IF NOT EXISTS bet_records_by_game ON bet_records(game_id)")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS bet_records_by_season ON bet_records(season)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS bet_records_by_date ON bet_records(published_date)"
        )


def clv(
    record: BetRecord, closing_line: float | None, closing_prob: float | None
) -> tuple[float | None, float | None]:
    """Selected-side points and same-line no-vig probability movement.

    Callers establish matching bookmaker/selection and quote timing first.
    ``closing_prob`` is the selected-side two-sided no-vig probability.
    """
    expected = {"home", "away"} if record.market in {"spread", "moneyline"} else {"over", "under"}
    if record.selection_side not in expected:
        return None, None
    points = None
    if record.line is not None and closing_line is not None:
        points = (
            closing_line - record.line
            if record.selection_side == "over"
            else record.line - closing_line
        )
    probability = None
    if (
        record.line == closing_line
        and record.opening_no_vig_probability is not None
        and closing_prob is not None
    ):
        probability = closing_prob - record.opening_no_vig_probability
    return points, probability


def _same_selection(first: BetRecord, other: BetRecord) -> bool:
    expected = {"home", "away"} if first.market in {"spread", "moneyline"} else {"over", "under"}
    return (
        first.selection_side in expected
        and first.selection_side == other.selection_side
        and first.bookmaker == other.bookmaker
        and first.kickoff_utc == other.kickoff_utc
        and not (
            first.quote_provider
            and other.quote_provider
            and first.quote_provider != other.quote_provider
        )
        and not (
            first.quote_provider_event_id
            and other.quote_provider_event_id
            and first.quote_provider_event_id != other.quote_provider_event_id
        )
    )


def is_priced(record: BetRecord) -> bool:
    """A real entry: published with a book quote (not ``N/A``) and not blocked as NO_BET."""
    return record.bookmaker not in {"N/A", ""} and record.stake_policy != "NO_BET"


def upgrade_unpriced_entry(connection: sqlite3.Connection, published: BetRecord) -> bool:
    """Replace an unpriced frozen entry with the first priced pre-kickoff publication.

    A cell first published before any book quoted it is frozen without a price, so it could
    never yield CLV, ROI or fire evidence. The first later publication that has a price
    (strictly before kickoff) becomes the entry; the original unpriced record is kept in
    ``unpriced_first_record`` with its time in ``unpriced_first_seen_at_utc``. A priced or
    graded entry is never touched. Returns True when the entry was replaced.
    """
    if not is_priced(published) or published.published_at_utc >= published.kickoff_utc:
        return False
    row = connection.execute(
        "SELECT record_json FROM bet_records WHERE bet_id = ?", (published.bet_id,)
    ).fetchone()
    if not row:
        return False
    current_raw = json.loads(row[0])
    current = BetRecord.from_dict(current_raw)
    if is_priced(current) or current.result is not None:
        return False
    if published.published_at_utc <= current.published_at_utc:
        return False
    upgraded = replace(
        published,
        unpriced_first_seen_at_utc=current.unpriced_first_seen_at_utc or current.published_at_utc,
        unpriced_first_record=current.unpriced_first_record or current_raw,
    )
    connection.execute(
        "UPDATE bet_records SET record_json = ?, published_date = ? WHERE bet_id = ?",
        (
            json.dumps(upgraded.to_dict()),
            upgraded.published_at_utc.date().isoformat(),
            published.bet_id,
        ),
    )
    return True


def _refresh_board_close(connection: sqlite3.Connection, published: BetRecord) -> None:
    """Retain a comparable paired board quote as a provisional close.

    The entry remains frozen. The actual quote timestamp, not its later publish
    time, determines the closing window. An observation close supersedes this.
    """
    quote_time = published.quote_timestamp_utc
    if quote_time is None or quote_time.utcoffset() is None:
        return
    if not (
        published.kickoff_utc - timedelta(hours=3)
        <= quote_time
        <= published.published_at_utc
        < published.kickoff_utc
    ):
        return
    row = connection.execute(
        "SELECT record_json FROM bet_records WHERE bet_id = ?", (published.bet_id,)
    ).fetchone()
    if not row:
        return
    current = BetRecord.from_dict(json.loads(row[0]))
    if current.closing_source == "observations" or current.result is not None:
        return
    if not _same_selection(current, published) or quote_time <= current.published_at_utc:
        return
    if current.closing_timestamp_utc is not None and quote_time <= current.closing_timestamp_utc:
        return
    complete = published.opening_no_vig_probability is not None
    points, probability = (
        clv(current, published.line, published.opening_no_vig_probability)
        if complete
        else (None, None)
    )
    updated = replace(
        current,
        closing_bookmaker=published.bookmaker,
        closing_line=published.line,
        closing_american_price=published.american_price,
        closing_implied_probability=published.implied_probability_book,
        closing_no_vig_probability=published.opening_no_vig_probability,
        closing_timestamp_utc=quote_time,
        closing_source="board_last_publish",
        clv_points=points,
        clv_probability=probability,
        clv_method=CLV_METHOD if complete else None,
    )
    connection.execute(
        "UPDATE bet_records SET record_json = ? WHERE bet_id = ?",
        (json.dumps(updated.to_dict()), published.bet_id),
    )


def dedupe_game_market(records: tuple[BetRecord, ...]) -> tuple[BetRecord, ...]:
    """Earliest entry per game/cell; inherit only validated, comparable later evidence.

    Raw legacy rows remain in storage. A later row's different side, bookmaker,
    line or price must not supply a result/ROI for the frozen first entry. Like
    ``upgrade_unpriced_entry``, an unpriced, ungraded first row (for example a legacy
    per-run row) gives way to the first priced publication strictly before kickoff.
    """
    best: dict[tuple[str, str, str], BetRecord] = {}
    for other in sorted(records, key=lambda item: (item.published_at_utc, item.bet_id)):
        key = (other.game_id, other.segment, other.market)
        first = best.get(key)
        if first is None:
            best[key] = other
            continue
        if (
            not is_priced(first)
            and first.result is None
            and is_priced(other)
            and other.published_at_utc < other.kickoff_utc
        ):
            best[key] = (
                other
                if other.unpriced_first_seen_at_utc is not None
                else replace(other, unpriced_first_seen_at_utc=first.published_at_utc)
            )
            continue
        if not _same_selection(first, other):
            continue
        close_time = other.closing_timestamp_utc
        if (
            other.clv_method == CLV_METHOD
            and other.closing_bookmaker == first.bookmaker
            and close_time is not None
            and close_time.utcoffset() is not None
            and first.published_at_utc < close_time < first.kickoff_utc
            and close_time >= first.kickoff_utc - timedelta(hours=3)
            and (
                first.clv_method != CLV_METHOD
                or first.closing_timestamp_utc is None
                or (
                    close_time >= first.closing_timestamp_utc
                    and (
                        first.closing_source != "observations"
                        or other.closing_source == "observations"
                    )
                )
            )
        ):
            points, probability = clv(first, other.closing_line, other.closing_no_vig_probability)
            first = replace(
                first,
                closing_bookmaker=other.closing_bookmaker,
                closing_line=other.closing_line,
                closing_american_price=other.closing_american_price,
                closing_implied_probability=other.closing_implied_probability,
                closing_no_vig_probability=other.closing_no_vig_probability,
                closing_timestamp_utc=close_time,
                closing_source=other.closing_source,
                clv_points=points,
                clv_probability=probability,
                clv_method=CLV_METHOD,
            )
        if (
            first.grading_method != GRADING_METHOD
            and other.grading_method == GRADING_METHOD
            and other.result is not None
            and first.line == other.line
            and first.american_price == other.american_price
        ):
            first = replace(
                first,
                result=other.result,
                result_home_score=other.result_home_score,
                result_away_score=other.result_away_score,
                result_segment_home=other.result_segment_home,
                result_segment_away=other.result_segment_away,
                graded_at_utc=other.graded_at_utc,
                won=other.won,
                roi=other.roi,
                grading_method=GRADING_METHOD,
            )
        best[key] = first
    return tuple(best.values())


def compute_clv_summary(records: tuple[BetRecord, ...]) -> ClvSummary:
    """Compute validated aggregate CLV and ROI statistics once per game/market."""
    records = dedupe_game_market(records)
    total_bets = len(records)
    if total_bets == 0:
        return ClvSummary(
            total_bets=0,
            bets_with_closing=0,
            bets_graded=0,
            mean_clv_points=None,
            mean_clv_probability=None,
            beat_close_count=0,
            beat_close_rate=None,
            won_count=0,
            lost_count=0,
            push_count=0,
            void_count=0,
            win_rate=None,
            roi=None,
            total_staked=0.0,
            total_profit=0.0,
        )

    # Preserve legacy rows as evidence; do not blend unverified historical metrics
    # with records graded under the corrected side/book rules.
    closing_records = tuple(r for r in records if r.clv_method == CLV_METHOD)
    graded_records = tuple(r for r in records if r.grading_method == GRADING_METHOD)
    bets_with_closing = sum(1 for r in closing_records if r.closing_bookmaker is not None)
    bets_graded = sum(1 for r in graded_records if r.result is not None)

    clv_points_values = [r.clv_points for r in closing_records if r.clv_points is not None]
    clv_probability_values = [
        r.clv_probability for r in closing_records if r.clv_probability is not None
    ]

    mean_clv_points = sum(clv_points_values) / len(clv_points_values) if clv_points_values else None
    mean_clv_probability = (
        sum(clv_probability_values) / len(clv_probability_values)
        if clv_probability_values
        else None
    )

    beat_close_count = sum(
        1 for r in closing_records if r.clv_probability is not None and r.clv_probability > 0
    )
    comparable_count = len(clv_probability_values)
    beat_close_rate = beat_close_count / comparable_count if comparable_count else None

    won_count = sum(1 for r in graded_records if r.won is True)
    lost_count = sum(1 for r in graded_records if r.won is False)
    push_count = sum(1 for r in graded_records if r.result == "push")
    void_count = sum(1 for r in graded_records if r.result == "void")

    graded_decided = won_count + lost_count
    win_rate = won_count / graded_decided if graded_decided > 0 else None

    settled_stakes = [
        r
        for r in graded_records
        if r.roi is not None and r.stake_amount is not None and r.stake_amount > 0
    ]
    total_staked = sum(r.stake_amount or 0.0 for r in settled_stakes)
    total_profit = sum((r.roi or 0.0) * (r.stake_amount or 0.0) for r in settled_stakes)
    roi = total_profit / total_staked if total_staked > 0 else None

    return ClvSummary(
        total_bets=total_bets,
        bets_with_closing=bets_with_closing,
        bets_graded=bets_graded,
        mean_clv_points=mean_clv_points,
        mean_clv_probability=mean_clv_probability,
        beat_close_count=beat_close_count,
        beat_close_rate=beat_close_rate,
        won_count=won_count,
        lost_count=lost_count,
        push_count=push_count,
        void_count=void_count,
        win_rate=win_rate,
        roi=roi,
        total_staked=total_staked,
        total_profit=total_profit,
    )
