"""Unified observation store interface supporting SQLite and Azure SQL backends."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Protocol

from gbsv_nfl.domain.models import DroppedQuote, OddsObservation
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observations import (
    ObservationStore as SqliteObservationStore,
)
from gbsv_nfl.storage.observations import (
    ObservationWriteResult,
    SilverWriteResult,
)
from gbsv_nfl.storage.sql_observations import SqlObservationStore

logger = logging.getLogger(__name__)


class ObservationStoreProtocol(Protocol):
    """Protocol for observation store backends."""

    def persist(self, observations: Iterable[OddsObservation]) -> ObservationWriteResult: ...

    def persist_dropped(self, dropped: Iterable[DroppedQuote]) -> tuple[int, int]: ...

    def persist_normalized(
        self,
        observations: Iterable[OddsObservation],
        dropped: Iterable[DroppedQuote],
    ) -> SilverWriteResult: ...

    def dropped_quotes(self, *, game_id: str | None = None) -> tuple[DroppedQuote, ...]: ...

    def for_provider_timestamp_date(self, observation_date: str) -> tuple[OddsObservation, ...]: ...

    def between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
    ) -> tuple[OddsObservation, ...]: ...

    def iter_between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
        latest_timestamps_per_key: int | None = None,
        order_by_game: bool = False,
    ) -> Iterator[OddsObservation]: ...

    def all(self) -> tuple[OddsObservation, ...]: ...


class DualWriteObservationStore:
    """Dual-write store that writes to both SQLite and SQL, reads from SQLite."""

    def __init__(
        self,
        sqlite_store: SqliteObservationStore,
        sql_store: SqlObservationStore,
    ) -> None:
        self.sqlite_store = sqlite_store
        self.sql_store = sql_store

    def persist(self, observations: Iterable[OddsObservation]) -> ObservationWriteResult:
        rows = tuple(observations)
        
        # Write to SQLite (primary)
        sqlite_result = self.sqlite_store.persist(rows)
        
        # Write to SQL (secondary)
        try:
            sql_result = self.sql_store.persist(rows)
            logger.info(
                "Dual-write: SQLite inserted=%d, SQL inserted=%d",
                sqlite_result.inserted_count,
                sql_result.inserted_count,
            )
        except Exception as error:
            logger.error(
                "Dual-write SQL persist failed: %s; SQLite write succeeded",
                error,
                exc_info=True,
            )
        
        return sqlite_result

    def persist_dropped(self, dropped: Iterable[DroppedQuote]) -> tuple[int, int]:
        rows = tuple(dropped)
        
        # Write to SQLite (primary)
        sqlite_result = self.sqlite_store.persist_dropped(rows)
        
        # Write to SQL (secondary)
        try:
            sql_result = self.sql_store.persist_dropped(rows)
            logger.info(
                "Dual-write dropped: SQLite inserted=%d, SQL inserted=%d",
                sqlite_result[0],
                sql_result[0],
            )
        except Exception as error:
            logger.error(
                "Dual-write SQL persist_dropped failed: %s; SQLite write succeeded",
                error,
                exc_info=True,
            )
        
        return sqlite_result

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

    # All read operations use SQLite
    def dropped_quotes(self, *, game_id: str | None = None) -> tuple[DroppedQuote, ...]:
        return self.sqlite_store.dropped_quotes(game_id=game_id)

    def for_provider_timestamp_date(self, observation_date: str) -> tuple[OddsObservation, ...]:
        return self.sqlite_store.for_provider_timestamp_date(observation_date)

    def between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
    ) -> tuple[OddsObservation, ...]:
        return self.sqlite_store.between_utc(start_utc, end_utc, game_ids=game_ids)

    def iter_between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
        latest_timestamps_per_key: int | None = None,
        order_by_game: bool = False,
    ) -> Iterator[OddsObservation]:
        # SQLite reads are local; the reduction hint is applied by the caller.
        del latest_timestamps_per_key
        return self.sqlite_store.iter_between_utc(
            start_utc, end_utc, game_ids=game_ids, order_by_game=order_by_game
        )

    def all(self) -> tuple[OddsObservation, ...]:
        return self.sqlite_store.all()


def create_observation_store(
    data_dir: Path,
    *,
    settings: Settings | None = None,
    read_only: bool = False,
) -> ObservationStoreProtocol:
    """Create observation store based on settings.
    
    Args:
        data_dir: Data directory for SQLite store
        settings: Settings instance (defaults to global Settings())
        
    Returns:
        Observation store implementation (SQLite, SQL, or Dual-write)
    """
    if settings is None:
        settings = Settings()
    
    backend = settings.store_backend.lower()

    # Dual mode reads from SQLite; read-only callers need not open (or wait on a
    # serverless resume of) Azure SQL.
    if read_only and backend == "dual":
        return SqliteObservationStore(data_dir)
    
    if backend == "sqlite":
        return SqliteObservationStore(data_dir)
    
    if backend in ("sql", "dual"):
        # Check SQL configuration
        if not settings.sql_server_name or not settings.sql_database_name:
            if backend == "sql":
                raise RuntimeError("SQL backend selected but SQL configuration is incomplete")
            logger.warning(
                "SQL backend requested but not configured; falling back to SQLite"
            )
            return SqliteObservationStore(data_dir)
        
        import os
        
        # Use AZURE_CLIENT_ID (standard) or fall back to AzureWebJobsStorage__clientId
        client_id = (
            os.environ.get("AZURE_CLIENT_ID", "").strip()
            or os.environ.get("AzureWebJobsStorage__clientId", "").strip()  # noqa: SIM112
        )
        
        sql_store = SqlObservationStore(
            server=settings.sql_server_name,
            database=settings.sql_database_name,
            client_id=client_id if client_id else None,
        )
        
        # Initialize schema
        try:
            sql_store.initialize_schema()
        except Exception as error:
            if backend == "sql":
                try:
                    sql_store.close()
                except Exception:
                    logger.warning("Could not close failed SQL observation store")
                raise RuntimeError("SQL observation store initialization failed") from error
            logger.error(
                "Failed to initialize SQL schema: %s; falling back to SQLite",
                error,
                exc_info=True,
            )
            return SqliteObservationStore(data_dir)
        
        if backend == "sql":
            return sql_store
        
        # Dual-write mode
        sqlite_store = SqliteObservationStore(data_dir)
        return DualWriteObservationStore(sqlite_store, sql_store)
    
    logger.warning(
        "Unknown store_backend=%s; falling back to SQLite",
        settings.store_backend,
    )
    return SqliteObservationStore(data_dir)
