"""Silver-layer storage for normalized odds observations."""

import logging
import sqlite3
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gbsv_nfl.domain.models import DroppedQuote, OddsObservation

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ObservationWriteResult:
    inserted_count: int
    duplicate_count: int


@dataclass(frozen=True, slots=True)
class SilverWriteResult:
    """One persist call covering mapped observations and unmappable (dropped) quotes."""

    observations: ObservationWriteResult
    dropped_inserted_count: int
    dropped_duplicate_count: int


class ObservationStore:
    """Local silver-layer odds storage keyed by deterministic observation IDs."""

    def __init__(self, root: Path) -> None:
        self.path = root / "silver" / "odds_observations.sqlite3"

    def persist(self, observations: Iterable[OddsObservation]) -> ObservationWriteResult:
        rows = tuple(observations)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            inserted_count = 0
            for observation in rows:
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO odds_observations "
                    "(observation_id, provider_timestamp_date, observation_json) VALUES (?, ?, ?)",
                    (
                        observation.observation_id,
                        observation.provider_timestamp_utc.date().isoformat(),
                        observation.model_dump_json(),
                    ),
                )
                inserted_count += cursor.rowcount
            connection.commit()
        finally:
            connection.close()
        return ObservationWriteResult(
            inserted_count=inserted_count,
            duplicate_count=len(rows) - inserted_count,
        )

    def persist_dropped(self, dropped: Iterable[DroppedQuote]) -> tuple[int, int]:
        """Idempotently store unmappable quotes; returns (inserted, duplicate) counts."""
        rows = tuple(dropped)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            inserted_count = 0
            for quote in rows:
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO dropped_quotes "
                    "(dropped_quote_id, game_id, reason, provider_timestamp_date, dropped_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        quote.dropped_quote_id,
                        quote.game_id,
                        quote.reason,
                        quote.provider_timestamp_utc.date().isoformat(),
                        quote.model_dump_json(),
                    ),
                )
                inserted_count += cursor.rowcount
            connection.commit()
        finally:
            connection.close()
        return inserted_count, len(rows) - inserted_count

    def persist_normalized(
        self,
        observations: Iterable[OddsObservation],
        dropped: Iterable[DroppedQuote],
    ) -> SilverWriteResult:
        write_result = self.persist(observations)
        dropped_inserted, dropped_duplicate = self.persist_dropped(dropped)
        return SilverWriteResult(
            observations=write_result,
            dropped_inserted_count=dropped_inserted,
            dropped_duplicate_count=dropped_duplicate,
        )

    def dropped_quotes(self, *, game_id: str | None = None) -> tuple[DroppedQuote, ...]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            if game_id is None:
                rows = connection.execute(
                    "SELECT dropped_json FROM dropped_quotes "
                    "ORDER BY provider_timestamp_date, dropped_quote_id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT dropped_json FROM dropped_quotes WHERE game_id = ? "
                    "ORDER BY provider_timestamp_date, dropped_quote_id",
                    (game_id,),
                ).fetchall()
        finally:
            connection.close()
        return tuple(DroppedQuote.model_validate_json(row[0]) for row in rows)

    def for_provider_timestamp_date(self, observation_date: str) -> tuple[OddsObservation, ...]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT observation_json FROM odds_observations "
                "WHERE provider_timestamp_date = ? ORDER BY observation_id",
                (observation_date,),
            ).fetchall()
        finally:
            connection.close()
        return tuple(OddsObservation.model_validate_json(row[0]) for row in rows)

    def between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
    ) -> tuple[OddsObservation, ...]:
        """Observations with ``start_utc <= provider_timestamp_utc <= end_utc``.

        Both bounds are explicit; no date is inferred from the current clock.
        ``game_ids`` (optional) restricts rows in SQL before JSON parsing.
        """
        return tuple(self.iter_between_utc(start_utc, end_utc, game_ids=game_ids))

    def iter_between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
        latest_timestamps_per_key: int | None = None,
        order_by_game: bool = False,
    ) -> Iterator[OddsObservation]:
        """Streaming form of :meth:`between_utc` (one parsed row at a time).

        ``latest_timestamps_per_key`` is a hint for remote stores; local SQLite
        returns every row and the caller reduces. ``order_by_game`` returns each
        game's rows contiguously (same per-game order) so callers can hold one
        game in memory at a time.
        """
        del latest_timestamps_per_key
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("between_utc requires timezone-aware bounds")
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        if end < start:
            raise ValueError("between_utc requires start_utc <= end_utc")
        dates: list[str] = []
        day = start.date()
        while day <= end.date():
            dates.append(day.isoformat())
            day += timedelta(days=1)
        params: list[str] = list(dates)
        game_filter = ""
        if game_ids is not None:
            ids = sorted(set(game_ids))
            if not ids:
                return
            game_filter = (
                " AND json_extract(observation_json, '$.game_id') IN ("
                + ",".join("?" for _ in ids)
                + ")"
            )
            params.extend(ids)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            placeholders = ",".join("?" for _ in dates)
            order = "provider_timestamp_date, observation_id"
            if order_by_game:
                order = f"json_extract(observation_json, '$.game_id'), {order}"
            result = connection.execute(
                "SELECT observation_json FROM odds_observations "
                f"WHERE provider_timestamp_date IN ({placeholders}){game_filter} "
                f"ORDER BY {order}",
                tuple(params),
            )
            for row in result:
                obs = OddsObservation.model_validate_json(row[0])
                if start <= obs.provider_timestamp_utc <= end:
                    yield obs
        finally:
            connection.close()

    def all(self) -> tuple[OddsObservation, ...]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT observation_json FROM odds_observations "
                "ORDER BY provider_timestamp_date, observation_id"
            ).fetchall()
        finally:
            connection.close()
        return tuple(OddsObservation.model_validate_json(row[0]) for row in rows)

    def snapshot_exists(
        self,
        snapshot_timestamp_utc: datetime,
        *,
        provider: str = "the_odds_api",
        event_id: str | None = None,
    ) -> bool:
        """Check if observations exist for a given snapshot timestamp.
        
        For sport-level queries (event_id=None), checks if any observations exist
        with the exact provider timestamp.
        
        For per-event queries, checks if observations exist for that specific event
        at the given timestamp.
        """
        if snapshot_timestamp_utc.tzinfo is None:
            raise ValueError("snapshot_timestamp_utc must be timezone-aware")
        
        snapshot_utc = snapshot_timestamp_utc.astimezone(UTC)
        snapshot_date = snapshot_utc.date().isoformat()
        
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            if event_id is None:
                cursor = connection.execute(
                    "SELECT 1 FROM odds_observations WHERE provider_timestamp_date = ? LIMIT 1",
                    (snapshot_date,),
                )
            else:
                cursor = connection.execute(
                    "SELECT 1 FROM odds_observations WHERE provider_timestamp_date = ? "
                    "AND json_extract(observation_json, '$.provider_event_id') = ? LIMIT 1",
                    (snapshot_date, event_id),
                )
            return cursor.fetchone() is not None
        finally:
            connection.close()

    def has_completed_snapshot(self, snapshot_key: str) -> bool:
        """Whether a historical snapshot request key was recorded as completed."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            cursor = connection.execute(
                "SELECT 1 FROM historical_snapshot_ledger WHERE snapshot_key = ? LIMIT 1",
                (snapshot_key,),
            )
            return cursor.fetchone() is not None
        finally:
            connection.close()

    def record_completed_snapshot(
        self, snapshot_key: str, *, completed_at_utc: datetime | None = None
    ) -> None:
        """Idempotently record a historical snapshot request key as completed."""
        completed = (completed_at_utc or datetime.now(UTC)).astimezone(UTC)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            connection.execute(
                "INSERT OR IGNORE INTO historical_snapshot_ledger "
                "(snapshot_key, completed_at_utc) VALUES (?, ?)",
                (snapshot_key, completed.isoformat()),
            )
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _initialize(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS odds_observations ("
            "observation_id TEXT PRIMARY KEY, "
            "provider_timestamp_date TEXT NOT NULL, "
            "observation_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS odds_observations_by_timestamp_date "
            "ON odds_observations(provider_timestamp_date)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS dropped_quotes ("
            "dropped_quote_id TEXT PRIMARY KEY, "
            "game_id TEXT NOT NULL, "
            "reason TEXT NOT NULL, "
            "provider_timestamp_date TEXT NOT NULL, "
            "dropped_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS dropped_quotes_by_game ON dropped_quotes(game_id)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS historical_snapshot_ledger ("
            "snapshot_key TEXT PRIMARY KEY, "
            "completed_at_utc TEXT NOT NULL)"
        )


def persist_with_blob_lock(
    data_dir: Path,
    observations: Iterable[OddsObservation],
    dropped: Iterable[DroppedQuote],
) -> SilverWriteResult:
    """Persist observations with store-level blob lock and conditional upload.
    
    Uses an infinite lease on the observation store blob to ensure exclusive access
    during the entire operation (download, modify, upload). Lease is guaranteed to
    be released in the finally block.
    
    Args:
        data_dir: Data directory root
        observations: Observations to persist
        dropped: Dropped quotes to persist
        
    Returns:
        Write result with inserted and duplicate counts
        
    Raises:
        RuntimeError: If blob persistence is not configured
        azure.core.exceptions.ResourceModifiedError: If concurrent write detected
    """
    import os

    from azure.core.exceptions import ResourceModifiedError
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient

    from gbsv_nfl.concurrency.locks import DistributedLock, LockAcquisitionError
    
    # Check blob configuration
    account = os.environ.get("AzureWebJobsStorage__accountName", "").strip()  # noqa: SIM112
    container_name = os.environ.get("GBSV_NFL_BLOB_CONTAINER", "").strip()
    client_id = os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112
    
    if not account or not container_name:
        # Fall back to local-only write (for local dev/testing)
        logger.warning("Blob persistence not configured; writing locally only")
        return ObservationStore(data_dir).persist_normalized(observations, dropped)
    
    # Set up blob clients
    credential = (
        DefaultAzureCredential(managed_identity_client_id=client_id)
        if client_id
        else DefaultAzureCredential()
    )
    blob_service = BlobServiceClient(
        account_url=f"https://{account}.blob.core.windows.net",
        credential=credential,
    )
    
    # Blob names
    store_blob_name = "silver/odds_observations.sqlite3"
    lock_blob_name = "locks/observation-store.lock"
    
    lock_blob = blob_service.get_blob_client(container_name, lock_blob_name)
    store_blob = blob_service.get_blob_client(container_name, store_blob_name)
    
    # Acquire infinite lease on lock blob
    lock = DistributedLock(lock_blob, "observation-store", duration_seconds=-1)
    try:
        lock.acquire(wait=False)
    except LockAcquisitionError as error:
        raise RuntimeError(
            "Another process is modifying the observation store"
        ) from error
    
    try:
        # Download current store with ETag
        from azure.core.exceptions import ResourceNotFoundError
        
        try:
            download_stream = store_blob.download_blob()
            current_data = bytes(download_stream.readall())
            current_etag = download_stream.properties.etag
            logger.info(
                "Downloaded observation store: %d bytes, etag=%s",
                len(current_data),
                current_etag[:16] if current_etag else "none",
            )
        except ResourceNotFoundError:
            current_data = None
            current_etag = None
            logger.info("Observation store does not exist; will create new")
        
        # Write to local temp file
        local_path = data_dir / store_blob_name
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        if current_data:
            local_path.write_bytes(current_data)
        
        # Persist observations locally
        result = ObservationStore(data_dir).persist_normalized(observations, dropped)
        
        # Read back modified store
        new_data = local_path.read_bytes()
        
        # Conditional upload with ETag check
        try:
            if current_etag is None:
                # Require blob does not exist
                store_blob.upload_blob(new_data, overwrite=False)
                logger.info("Created observation store blob: %d bytes", len(new_data))
            else:
                # Require ETag match
                from azure.core import MatchConditions
                
                store_blob.upload_blob(
                    new_data,
                    overwrite=True,
                    etag=current_etag,
                    match_condition=MatchConditions.IfNotModified,
                )
                logger.info(
                    "Updated observation store blob: %d bytes, previous_etag=%s",
                    len(new_data),
                    current_etag[:16] if current_etag else "none",
                )
        except ResourceModifiedError as error:
            logger.error(
                "Observation store was modified concurrently; upload failed"
            )
            raise RuntimeError(
                "Concurrent modification detected; another process wrote to the store"
            ) from error
        
        return result
        
    finally:
        lock.release()


class HistoricalObservationStore(ObservationStore):
    """Separate store for historical backfill data with source tagging."""

    def __init__(self, root: Path) -> None:
        self.path = root / "silver" / "historical_odds_observations.sqlite3"
        self._root = root
