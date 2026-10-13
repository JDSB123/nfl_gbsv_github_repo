"""Azure SQL backend for normalized odds observations."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Iterator
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from gbsv_nfl.domain.models import DroppedQuote, OddsObservation
from gbsv_nfl.storage.observations import ObservationWriteResult, SilverWriteResult

if TYPE_CHECKING:
    import pyodbc

logger = logging.getLogger(__name__)

LOGIN_TIMEOUT_SECONDS = 30
CONNECT_ATTEMPTS = 3
CONNECT_BACKOFF_SECONDS = 5


class SqlObservationStore:
    """Azure SQL backend for odds observations with Entra-authenticated connection."""

    def __init__(
        self,
        *,
        server: str,
        database: str,
        client_id: str | None = None,
    ) -> None:
        """Initialize SQL observation store.
        
        Args:
            server: SQL server FQDN (e.g., azsqlw4mvyt43ca5us.database.windows.net)
            database: Database name (e.g., gbsv-nfl-observations)
            client_id: Managed identity client ID (azidw4mvyt43ca5us) for authentication
        """
        self.server = server
        self.database = database
        self.client_id = client_id
        self._connection: pyodbc.Connection | None = None

    def _get_connection(self) -> pyodbc.Connection:
        """Get or create authenticated SQL connection using Managed Identity."""
        if self._connection is not None:
            return self._connection

        import struct

        import pyodbc
        from azure.identity import DefaultAzureCredential

        # Get access token for Azure SQL
        credential = (
            DefaultAzureCredential(managed_identity_client_id=self.client_id)
            if self.client_id
            else DefaultAzureCredential()
        )
        token = credential.get_token("https://database.windows.net/.default")
        
        # Convert token to format expected by SQL_COPT_SS_ACCESS_TOKEN
        token_bytes = token.token.encode("utf-16-le")
        token_struct = struct.pack(f"<I{len(token_bytes)}s", len(token_bytes), token_bytes)
        
        # Build connection string
        conn_str = (
            f"DRIVER={{ODBC Driver 18 for SQL Server}};"
            f"SERVER={self.server};"
            f"DATABASE={self.database};"
            f"Encrypt=yes;"
            f"TrustServerCertificate=no;"
        )
        
        # Connect with token. Serverless databases may be auto-paused; the first
        # login triggers a resume that can exceed the default 15s login timeout,
        # so use a longer timeout and retry with backoff.
        import time

        last_error: Exception | None = None
        for attempt in range(1, CONNECT_ATTEMPTS + 1):
            try:
                self._connection = pyodbc.connect(
                    conn_str,
                    attrs_before={1256: token_struct},  # SQL_COPT_SS_ACCESS_TOKEN = 1256
                    timeout=LOGIN_TIMEOUT_SECONDS,
                )
                break
            except pyodbc.Error as error:
                last_error = error
                if attempt == CONNECT_ATTEMPTS:
                    raise
                delay = CONNECT_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "SQL connect attempt %d/%d failed (%s); retrying in %ds "
                    "(serverless resume likely)",
                    attempt,
                    CONNECT_ATTEMPTS,
                    type(error).__name__,
                    delay,
                )
                time.sleep(delay)
        if self._connection is None:  # pragma: no cover - defensive
            raise RuntimeError("SQL connection failed") from last_error
        
        logger.info(
            "Connected to SQL observation store: server=%s, database=%s",
            self.server,
            self.database,
        )
        
        return self._connection

    def close(self) -> None:
        """Close SQL connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def initialize_schema(self) -> None:
        """Create tables and indexes if they don't exist (idempotent)."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Observations table
        cursor.execute("""
            IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'odds_observations')
            CREATE TABLE odds_observations (
                observation_id NVARCHAR(255) PRIMARY KEY,
                provider_timestamp_date DATE NOT NULL,
                observation_json NVARCHAR(MAX) NOT NULL,
                created_at DATETIME2 DEFAULT GETUTCDATE()
            )
        """)
        
        cursor.execute("""
            IF NOT EXISTS (
                SELECT * FROM sys.indexes 
                WHERE name = 'IX_odds_observations_timestamp_date' 
                AND object_id = OBJECT_ID('odds_observations')
            )
            CREATE INDEX IX_odds_observations_timestamp_date 
            ON odds_observations(provider_timestamp_date)
        """)
        
        # Dropped quotes table
        cursor.execute("""
            IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'dropped_quotes')
            CREATE TABLE dropped_quotes (
                dropped_quote_id NVARCHAR(255) PRIMARY KEY,
                game_id NVARCHAR(100) NOT NULL,
                reason NVARCHAR(500) NOT NULL,
                provider_timestamp_date DATE NOT NULL,
                dropped_json NVARCHAR(MAX) NOT NULL,
                created_at DATETIME2 DEFAULT GETUTCDATE()
            )
        """)
        
        cursor.execute("""
            IF NOT EXISTS (
                SELECT * FROM sys.indexes 
                WHERE name = 'IX_dropped_quotes_game_id' 
                AND object_id = OBJECT_ID('dropped_quotes')
            )
            CREATE INDEX IX_dropped_quotes_game_id 
            ON dropped_quotes(game_id)
        """)
        
        conn.commit()
        logger.info("SQL observation store schema initialized")

    def persist(self, observations: Iterable[OddsObservation]) -> ObservationWriteResult:
        """Persist observations to SQL with upsert semantics."""
        rows = tuple(observations)
        if not rows:
            return ObservationWriteResult(inserted_count=0, duplicate_count=0)
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        inserted_count = 0
        duplicate_count = 0
        
        for observation in rows:
            # Use MERGE for upsert
            cursor.execute(
                """
                MERGE INTO odds_observations AS target
                USING (VALUES (?, ?, ?)) AS source (
                    observation_id, provider_timestamp_date, observation_json
                )
                ON target.observation_id = source.observation_id
                WHEN NOT MATCHED THEN
                    INSERT (observation_id, provider_timestamp_date, observation_json)
                    VALUES (
                        source.observation_id,
                        source.provider_timestamp_date,
                        source.observation_json
                    );
                """,
                (
                    observation.observation_id,
                    observation.provider_timestamp_utc.date().isoformat(),
                    observation.model_dump_json(),
                ),
            )
            if cursor.rowcount > 0:
                inserted_count += 1
            else:
                duplicate_count += 1
        
        conn.commit()
        
        return ObservationWriteResult(
            inserted_count=inserted_count,
            duplicate_count=duplicate_count,
        )

    def persist_dropped(self, dropped: Iterable[DroppedQuote]) -> tuple[int, int]:
        """Idempotently store unmappable quotes; returns (inserted, duplicate) counts."""
        rows = tuple(dropped)
        if not rows:
            return (0, 0)
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        inserted_count = 0
        duplicate_count = 0
        
        for quote in rows:
            cursor.execute(
                """
                MERGE INTO dropped_quotes AS target
                USING (VALUES (?, ?, ?, ?, ?)) AS source (
                    dropped_quote_id, game_id, reason, provider_timestamp_date, dropped_json
                )
                ON target.dropped_quote_id = source.dropped_quote_id
                WHEN NOT MATCHED THEN
                    INSERT (
                        dropped_quote_id, game_id, reason, provider_timestamp_date, dropped_json
                    )
                    VALUES (
                        source.dropped_quote_id,
                        source.game_id,
                        source.reason,
                        source.provider_timestamp_date,
                        source.dropped_json
                    );
                """,
                (
                    quote.dropped_quote_id,
                    quote.game_id,
                    quote.reason,
                    quote.provider_timestamp_utc.date().isoformat(),
                    quote.model_dump_json(),
                ),
            )
            if cursor.rowcount > 0:
                inserted_count += 1
            else:
                duplicate_count += 1
        
        conn.commit()
        
        return (inserted_count, duplicate_count)

    def persist_normalized(
        self,
        observations: Iterable[OddsObservation],
        dropped: Iterable[DroppedQuote],
    ) -> SilverWriteResult:
        """Persist observations and dropped quotes."""
        write_result = self.persist(observations)
        dropped_inserted, dropped_duplicate = self.persist_dropped(dropped)
        return SilverWriteResult(
            observations=write_result,
            dropped_inserted_count=dropped_inserted,
            dropped_duplicate_count=dropped_duplicate,
        )

    def dropped_quotes(self, *, game_id: str | None = None) -> tuple[DroppedQuote, ...]:
        """Retrieve dropped quotes, optionally filtered by game_id."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        if game_id is None:
            cursor.execute(
                "SELECT dropped_json FROM dropped_quotes "
                "ORDER BY provider_timestamp_date, dropped_quote_id"
            )
        else:
            cursor.execute(
                "SELECT dropped_json FROM dropped_quotes WHERE game_id = ? "
                "ORDER BY provider_timestamp_date, dropped_quote_id",
                (game_id,),
            )
        
        rows = cursor.fetchall()
        return tuple(DroppedQuote.model_validate_json(row[0]) for row in rows)

    def for_provider_timestamp_date(self, observation_date: str) -> tuple[OddsObservation, ...]:
        """Retrieve observations for a specific provider timestamp date."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT observation_json FROM odds_observations "
            "WHERE provider_timestamp_date = ? "
            "ORDER BY observation_id",
            (observation_date,),
        )
        
        rows = cursor.fetchall()
        return tuple(OddsObservation.model_validate_json(row[0]) for row in rows)

    def between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
    ) -> tuple[OddsObservation, ...]:
        """Observations with ``start_utc <= provider_timestamp_utc <= end_utc``."""
        return tuple(self.iter_between_utc(start_utc, end_utc, game_ids=game_ids))

    def iter_between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
    ) -> Iterator[OddsObservation]:
        """Streaming form of :meth:`between_utc`."""
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("between_utc requires timezone-aware bounds")
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        if end < start:
            raise ValueError("between_utc requires start_utc <= end_utc")

        dates: list[str] = []
        cursor_date = start.date()
        while cursor_date <= end.date():
            dates.append(cursor_date.isoformat())
            cursor_date += timedelta(days=1)
        params: list[str] = list(dates)
        game_filter = ""
        if game_ids is not None:
            ids = sorted(set(game_ids))
            if not ids:
                return
            game_filter = (
                " AND JSON_VALUE(observation_json, '$.game_id') IN ("
                + ",".join("?" for _ in ids)
                + ")"
            )
            params.extend(ids)

        conn = self._get_connection()
        cursor = conn.cursor()
        placeholders = ",".join("?" for _ in dates)
        cursor.execute(
            f"SELECT observation_json FROM odds_observations "
            f"WHERE provider_timestamp_date IN ({placeholders}){game_filter} "
            f"ORDER BY provider_timestamp_date, observation_id",
            tuple(params),
        )
        for row in cursor:
            obs = OddsObservation.model_validate_json(row[0])
            if start <= obs.provider_timestamp_utc <= end:
                yield obs

    def all(self) -> tuple[OddsObservation, ...]:
        """Retrieve all observations (use with caution for large datasets)."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT observation_json FROM odds_observations "
            "ORDER BY provider_timestamp_date, observation_id"
        )
        
        rows = cursor.fetchall()
        return tuple(OddsObservation.model_validate_json(row[0]) for row in rows)
