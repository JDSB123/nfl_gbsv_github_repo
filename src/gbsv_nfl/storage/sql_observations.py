"""Azure SQL backend for normalized odds observations."""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Collection, Iterable, Iterator
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from gbsv_nfl.domain.models import DroppedQuote, OddsObservation
from gbsv_nfl.storage.observations import ObservationWriteResult, SilverWriteResult


def typed_values(observation: OddsObservation) -> tuple[str, str, str, str, str, str]:
    """Typed-column values matching ``_TYPED_SET``'s JSON_VALUE projection exactly."""
    # The exact string JSON_VALUE('$.provider_timestamp_utc') would read back.
    ts = json.loads(observation.model_dump_json(include={"provider_timestamp_utc"}))[
        "provider_timestamp_utc"
    ]
    return (
        observation.bookmaker,
        str(observation.segment),
        str(observation.market),
        observation.side,
        "true" if observation.is_live else "false",
        str(ts),
    )


if TYPE_CHECKING:
    import pyodbc

logger = logging.getLogger(__name__)

LOGIN_TIMEOUT_SECONDS = 30
CONNECT_ATTEMPTS = 3
CONNECT_BACKOFF_SECONDS = 5
SCHEMA_INIT_ATTEMPTS = 4
SCHEMA_INIT_BACKOFF_SECONDS = 5
# Azure SQL serverless resume / transient availability. Never retry quota exhaustion
# ("monthly free amount allowance") or auth failures (18456): they will not clear.
TRANSIENT_SQL_MARKERS = (
    "40613",
    "40197",
    "40501",
    "49918",
    "49919",
    "49920",
    "is not currently available",
    "Communication link failure",
    "Login timeout expired",
)
PERMANENT_SQL_MARKERS = ("free amount allowance", "18456")
# A resumable index slice ending at MAX_DURATION can drop the session.
_DISCONNECT_MARKERS = (
    "08S01",
    "TCP Provider",
    "Communication link failure",
    # Live 2026-11-16 04:19Z: the slice end surfaces first as HY000 on the DDL.
    "Connection may have been terminated by the server",
)


def is_transient_resume_error(error: BaseException) -> bool:
    text = str(error)
    if any(m in text for m in PERMANENT_SQL_MARKERS):
        return False
    return any(m in text for m in TRANSIENT_SQL_MARKERS)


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
        self._has_game_id_column: bool | None = None
        self._has_typed_columns: bool | None = None
        self._has_readiness_index: bool | None = None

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

    _TYPED_SET = (
        "bookmaker = CAST(JSON_VALUE(observation_json, '$.bookmaker') AS NVARCHAR(100)), "
        "segment = CAST(JSON_VALUE(observation_json, '$.segment') AS NVARCHAR(16)), "
        "market = CAST(JSON_VALUE(observation_json, '$.market') AS NVARCHAR(40)), "
        "side = CAST(JSON_VALUE(observation_json, '$.side') AS NVARCHAR(200)), "
        "is_live = CAST(JSON_VALUE(observation_json, '$.is_live') AS NVARCHAR(5)), "
        "quote_ts = TRY_CONVERT(datetimeoffset(7), "
        "JSON_VALUE(observation_json, '$.provider_timestamp_utc'), 127)"
    )

    def _typed_columns_added(self, cursor: Any) -> bool:
        row = cursor.execute("SELECT COL_LENGTH('odds_observations', 'quote_ts')").fetchone()
        return bool(row and row[0] is not None)

    def typed_backfill_step(
        self, *, after: str = "", batch: int = 5000, max_seconds: float = 150.0
    ) -> dict[str, Any]:
        """One time-bounded step of the typed-column migration.

        Plain nullable columns (metadata-only ADD), keyset-batched UPDATEs with
        a commit per batch (short locks; never on the connect path), then an
        ONLINE index build once every row is filled. Idempotent and resumable
        via ``after`` -> ``next_after``.
        """
        import time

        started = time.monotonic()
        conn = self._get_connection()
        cursor = conn.cursor()
        if not self._typed_columns_added(cursor):
            cursor.execute(
                "ALTER TABLE odds_observations ADD bookmaker NVARCHAR(100) NULL, "
                "segment NVARCHAR(16) NULL, market NVARCHAR(40) NULL, "
                "side NVARCHAR(200) NULL, is_live NVARCHAR(5) NULL, "
                "quote_ts datetimeoffset(7) NULL"
            )
            conn.commit()
        updated = 0
        cursor_key = after
        while time.monotonic() - started < max_seconds:
            row = cursor.execute(
                "SELECT MAX(observation_id), COUNT(*) FROM (SELECT TOP (?) observation_id "
                "FROM odds_observations WHERE observation_id > ? ORDER BY observation_id) t",
                (batch, cursor_key),
            ).fetchone()
            if not row or not row[1]:
                cursor_key = ""
                break
            upper = str(row[0])
            cursor.execute(
                f"UPDATE odds_observations SET {self._TYPED_SET} "
                "WHERE observation_id > ? AND observation_id <= ? AND quote_ts IS NULL",
                (cursor_key, upper),
            )
            updated += max(cursor.rowcount, 0)
            conn.commit()
            cursor_key = upper
        result: dict[str, Any] = {
            "action": "typed_backfill",
            "after": after,
            "updated": updated,
            "next_after": cursor_key or None,
            "elapsed_s": round(time.monotonic() - started, 1),
        }
        if cursor_key:
            return result
        # Keyset pass complete: fill rows inserted meanwhile, then build the index.
        cursor.execute(
            f"UPDATE odds_observations SET {self._TYPED_SET} WHERE quote_ts IS NULL"
        )
        result["late_filled"] = max(cursor.rowcount, 0)
        conn.commit()
        cursor.execute("""
            IF NOT EXISTS (
                SELECT * FROM sys.indexes
                WHERE name = 'IX_odds_observations_latest'
                AND object_id = OBJECT_ID('odds_observations')
            )
            CREATE INDEX IX_odds_observations_latest
            ON odds_observations(game_id, bookmaker, segment, market, side, quote_ts DESC)
            INCLUDE (is_live) WITH (ONLINE = ON)
        """)
        conn.commit()
        result["index_ready"] = True
        result["elapsed_s"] = round(time.monotonic() - started, 1)
        self._has_typed_columns = None
        return result

    READINESS_INDEX = "IX_odds_observations_quote_ts"

    def readiness_index_state(self, cursor: Any | None = None) -> str:
        """``ready``, ``paused``/``running`` (resumable build), or ``missing``."""
        cursor = cursor or self._get_connection().cursor()
        row = cursor.execute(
            "SELECT state_desc, percent_complete FROM sys.index_resumable_operations "
            "WHERE name = ? AND object_id = OBJECT_ID('odds_observations')",
            (self.READINESS_INDEX,),
        ).fetchone()
        if row is not None:
            return str(row[0]).lower()
        row = cursor.execute(
            "SELECT 1 FROM sys.indexes WHERE name = ? "
            "AND object_id = OBJECT_ID('odds_observations')",
            (self.READINESS_INDEX,),
        ).fetchone()
        return "ready" if row is not None else "missing"

    def readiness_index_step(self, *, max_minutes: int = 3) -> dict[str, Any]:
        """Versioned migration 2026-11-16: quote_ts index for the readiness window.

        The readiness count read every row of the window's UTC dates and parsed
        six JSON_VALUEs per row (~390-410 s per snapshot rebuild on the serverless
        store). Keying on the typed ``quote_ts`` column lets it seek the window and
        read only those rows. Built ONLINE and RESUMABLE in ``max_minutes`` slices
        (an operator/CI step, never a request or timer path); each call starts or
        resumes the build until ``index_ready``. Idempotent. Plain typed columns
        only: resumable builds cannot include computed columns.
        """
        import time

        started = time.monotonic()
        minutes = max(1, min(10, int(max_minutes)))
        conn = self._get_connection()
        if not self._typed_columns_added(conn.cursor()):
            return {"action": "readiness_index", "state": "typed_columns_missing"}
        before = self.readiness_index_state()
        result: dict[str, Any] = {"action": "readiness_index", "state_before": before}
        if before in {"ready", "running"}:
            result["state"] = before
            result["index_ready"] = before == "ready"
            return result
        # Resumable DDL cannot run inside a transaction (pyodbc's default).
        previous = conn.autocommit
        conn.autocommit = True
        disconnected = False
        try:
            cursor = conn.cursor()
            if before == "paused":
                statement = (
                    f"ALTER INDEX {self.READINESS_INDEX} ON odds_observations "
                    f"RESUME WITH (MAX_DURATION = {minutes} MINUTES)"
                )
            else:
                statement = (
                    f"CREATE INDEX {self.READINESS_INDEX} ON odds_observations(quote_ts) "
                    "INCLUDE (bookmaker, segment, market) "
                    f"WITH (ONLINE = ON, RESUMABLE = ON, MAX_DURATION = {minutes} MINUTES)"
                )
            try:
                cursor.execute(statement)
            except Exception as error:
                # MAX_DURATION elapsed: the build pauses (progress kept) and the server
                # ends the statement, observed as a pause error or a dropped session
                # (08S01 / TCP 104). Anything else is a real failure.
                text = str(error)
                disconnected = any(m in text for m in _DISCONNECT_MARKERS)
                if "pause" not in text.lower() and not disconnected:
                    raise
                result["paused_by_max_duration"] = True
        finally:
            if disconnected:
                with contextlib.suppress(Exception):
                    conn.close()
                self._connection = None
            else:
                conn.autocommit = previous
        conn = self._get_connection()
        state = self.readiness_index_state()
        result["state"] = state
        result["index_ready"] = state == "ready"
        if state != "ready":
            row = conn.cursor().execute(
                "SELECT percent_complete FROM sys.index_resumable_operations WHERE name = ?",
                (self.READINESS_INDEX,),
            ).fetchone()
            result["percent_complete"] = float(row[0]) if row else None
        result["elapsed_s"] = round(time.monotonic() - started, 1)
        self._has_readiness_index = None
        return result

    def readiness_index_ready(self, cursor: Any) -> bool:
        if self._has_readiness_index is None:
            self._has_readiness_index = self.readiness_index_state(cursor) == "ready"
        return self._has_readiness_index

    def _fill_typed_for_dates(self, cursor: Any, dates: Iterable[str]) -> None:
        """Populate typed columns for freshly inserted rows (best-effort)."""
        day_list = sorted(set(dates))
        if not day_list or not self._typed_columns_added(cursor):
            return
        marks = ",".join("?" for _ in day_list)
        cursor.execute(
            f"UPDATE odds_observations SET {self._TYPED_SET} "
            f"WHERE provider_timestamp_date IN ({marks}) AND quote_ts IS NULL",
            tuple(day_list),
        )

    def _fill_typed_for_games(self, conn: Any, cursor: Any, game_ids: list[str]) -> None:
        """Fill typed columns for any unfilled rows of these games (index seek, best-effort).

        Replaces the former table-wide ``NOT EXISTS (... quote_ts IS NULL)`` gate, which
        scanned the whole table on every new store and, once a single unfilled row
        existed, switched every board read to the full JSON path (2026-10-21: snapshot
        and board reads grew from minutes to >1 h and board rebuilds were killed).
        """
        if not game_ids:
            return
        marks = ",".join("?" for _ in game_ids)
        try:
            cursor.execute(
                f"UPDATE odds_observations SET {self._TYPED_SET} "
                f"WHERE game_id IN ({marks}) AND quote_ts IS NULL",
                tuple(game_ids),
            )
            conn.commit()
        except Exception as error:  # rows that stay unfilled are simply not ranked
            logger.warning("typed column fill for board games failed: %s", error)

    def _typed_columns_exist(self, cursor: Any) -> bool:
        if self._has_typed_columns is None:
            row = cursor.execute(
                "SELECT CASE WHEN COL_LENGTH('odds_observations', 'quote_ts') IS NOT NULL "
                "AND EXISTS (SELECT 1 FROM sys.indexes WHERE name = "
                "'IX_odds_observations_latest' AND object_id = OBJECT_ID('odds_observations')) "
                "THEN 1 ELSE 0 END"
            ).fetchone()
            self._has_typed_columns = bool(row and row[0])
        return self._has_typed_columns

    def _game_id_column_exists(self, cursor: Any) -> bool:
        if self._has_game_id_column is None:
            row = cursor.execute(
                "SELECT COL_LENGTH('odds_observations', 'game_id')"
            ).fetchone()
            self._has_game_id_column = bool(row and row[0] is not None)
        return self._has_game_id_column

    def close(self) -> None:
        """Close SQL connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def initialize_schema(self) -> None:
        """Create tables/indexes (idempotent), retrying across a serverless resume."""
        import time

        for attempt in range(1, SCHEMA_INIT_ATTEMPTS + 1):
            try:
                self._initialize_schema_once()
                return
            except Exception as error:
                if attempt == SCHEMA_INIT_ATTEMPTS or not is_transient_resume_error(error):
                    raise
                delay = SCHEMA_INIT_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "SQL schema init attempt %d/%d hit a transient/resume error; "
                    "reconnecting in %ds",
                    attempt,
                    SCHEMA_INIT_ATTEMPTS,
                    delay,
                )
                try:
                    self.close()
                except Exception:  # broken link; drop it and reconnect
                    self._connection = None
                time.sleep(delay)

    def _initialize_schema_once(self) -> None:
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
        
        # Persisted game_id (idempotent; adding a PERSISTED computed column
        # backfills existing rows) + index so per-game reads avoid a JSON scan.
        cursor.execute("""
            IF COL_LENGTH('odds_observations', 'game_id') IS NULL
            ALTER TABLE odds_observations ADD game_id AS
                CAST(JSON_VALUE(observation_json, '$.game_id') AS NVARCHAR(100)) PERSISTED
        """)
        cursor.execute("""
            IF NOT EXISTS (
                SELECT * FROM sys.indexes
                WHERE name = 'IX_odds_observations_game_date'
                AND object_id = OBJECT_ID('odds_observations')
            )
            CREATE INDEX IX_odds_observations_game_date
            ON odds_observations(game_id, provider_timestamp_date)
        """)
        self._has_game_id_column = True
        # Typed-column backfill is a multi-minute size-of-data ALTER; running it on
        # every connect hung request paths (230s timeouts kill and roll it back).
        # It must be applied out-of-band via ensure_typed_columns(); the fast board
        # path activates only once the columns and index exist.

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
        import time

        started = time.monotonic()
        conn = self._get_connection()
        cursor = conn.cursor()
        
        inserted_count = 0
        duplicate_count = 0
        
        typed = self._typed_columns_added(cursor)
        for observation in rows:
            # Use MERGE for upsert. Typed columns are written in the same statement:
            # a row whose quote_ts is NULL is invisible to the ranked board/card read,
            # so it must never depend on a later best-effort UPDATE (2026-10-22).
            if typed:
                cursor.execute(
                    """
                MERGE INTO odds_observations AS target
                USING (VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)) AS source (
                    observation_id, provider_timestamp_date, observation_json,
                    bookmaker, segment, market, side, is_live, quote_ts
                )
                ON target.observation_id = source.observation_id
                WHEN NOT MATCHED THEN
                    INSERT (observation_id, provider_timestamp_date, observation_json,
                        bookmaker, segment, market, side, is_live, quote_ts)
                    VALUES (
                        source.observation_id,
                        source.provider_timestamp_date,
                        source.observation_json,
                        source.bookmaker,
                        source.segment,
                        source.market,
                        source.side,
                        source.is_live,
                        TRY_CONVERT(datetimeoffset(7), source.quote_ts, 127)
                    );
                """,
                    (
                        observation.observation_id,
                        observation.provider_timestamp_utc.date().isoformat(),
                        observation.model_dump_json(),
                        *typed_values(observation),
                    ),
                )
                if cursor.rowcount > 0:
                    inserted_count += 1
                else:
                    duplicate_count += 1
                continue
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
        # The typed MERGE already wrote quote_ts with the same TRY_CONVERT of the same
        # timestamp string the fill would read back, so a post-insert UPDATE could only
        # rewrite NULL with NULL -- yet it scanned every row of the quote date (one per
        # event, per capture). Fill only for stores without typed columns in the MERGE.
        if inserted_count and not typed:
            try:
                self._fill_typed_for_dates(
                    cursor, (o.provider_timestamp_utc.date().isoformat() for o in rows)
                )
                conn.commit()
            except Exception:
                logger.warning("typed-column fill after persist failed", exc_info=True)
                with contextlib.suppress(Exception):
                    conn.rollback()

        logger.info(
            "SQL_PERSIST: rows=%d inserted=%d duplicate=%d elapsed_s=%.1f",
            len(rows),
            inserted_count,
            duplicate_count,
            time.monotonic() - started,
        )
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

    def count_between_utc(self, start_utc: datetime, end_utc: datetime) -> int:
        """Exact ``len(between_utc(start, end))`` without reading observation JSON.

        ``check_odds_freshness`` only needs to know whether any quote exists in the
        last few hours; materialising the whole window read every row of the UTC date
        (~300 s per call on the serverless store). With the typed columns and the
        quote_ts index this is an index-range count, plus the (normally empty) rows
        whose typed columns are still NULL, read from canonical JSON.
        """
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("between_utc requires timezone-aware bounds")
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        if end < start:
            raise ValueError("between_utc requires start_utc <= end_utc")
        cursor = self._get_connection().cursor()
        if not (self._typed_columns_exist(cursor) and self.readiness_index_ready(cursor)):
            return sum(1 for _ in self.iter_between_utc(start, end))
        bounds = (start.isoformat(), end.isoformat())
        typed = cursor.execute(
            "SELECT COUNT_BIG(*) FROM odds_observations "
            f"WITH (INDEX({self.READINESS_INDEX})) "
            "WHERE quote_ts >= CONVERT(datetimeoffset(7), ?, 127) "
            "AND quote_ts <= CONVERT(datetimeoffset(7), ?, 127)",
            bounds,
        ).fetchone()
        untyped = cursor.execute(
            "SELECT COUNT_BIG(*) FROM odds_observations WHERE quote_ts IS NULL "
            "AND provider_timestamp_date >= ? AND provider_timestamp_date <= ? "
            "AND TRY_CONVERT(datetimeoffset(7), "
            "JSON_VALUE(observation_json, '$.provider_timestamp_utc'), 127) "
            "BETWEEN CONVERT(datetimeoffset(7), ?, 127) AND CONVERT(datetimeoffset(7), ?, 127)",
            (start.date().isoformat(), end.date().isoformat(), *bounds),
        ).fetchone()
        return int(typed[0] if typed else 0) + int(untyped[0] if untyped else 0)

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
        latest_timestamps_per_key: int | None = None,
        order_by_game: bool = False,
    ) -> Iterator[OddsObservation]:
        """Streaming form of :meth:`between_utc`.

        ``order_by_game`` returns each game's rows contiguously (same per-game
        order) so callers can hold one game in memory at a time.

        ``latest_timestamps_per_key`` (with ``game_ids``) pushes the board's
        reduction into SQL: only non-live rows at the N latest provider
        timestamps per (game, book, segment, market, side) are returned.
        Callers must still apply their exact availability filter.
        """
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
        params: list[object] = list(dates)
        conn = self._get_connection()
        cursor = conn.cursor()
        use_column = game_ids is not None and self._game_id_column_exists(cursor)
        game_expr = "game_id" if use_column else "JSON_VALUE(observation_json, '$.game_id')"
        game_filter = ""
        if game_ids is not None:
            ids = sorted(set(game_ids))
            if not ids:
                return
            game_filter = f" AND {game_expr} IN (" + ",".join("?" for _ in ids) + ")"
            params.extend(ids)
        placeholders = ",".join("?" for _ in dates)
        where = f"WHERE provider_timestamp_date IN ({placeholders}){game_filter}"
        if use_column:
            # Seek on the persisted game_id index. A long date IN-list (training
            # reads use a 400-day window) made the optimizer scan the table per
            # call; the provider-timestamp bound is applied below in Python.
            params = params[len(dates) :]
            where = "WHERE" + game_filter.removeprefix(" AND")
        reduced = (
            latest_timestamps_per_key is not None
            and use_column
            and self._typed_columns_exist(cursor)
        )
        if reduced:
            # Narrow index scan + window rank on typed columns, then key lookup
            # of the JSON only for the kept rows.
            ids_params = list(params)  # already game ids only (use_column)
            self._fill_typed_for_games(conn, cursor, [str(i) for i in ids_params])
            params = [
                *ids_params,
                start.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                end.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                latest_timestamps_per_key,
            ]
            id_marks = ",".join("?" for _ in ids_params)
            sql = (
                "WITH r AS (SELECT observation_id, DENSE_RANK() OVER ("
                "PARTITION BY game_id, bookmaker, segment, market, side "
                "ORDER BY quote_ts DESC) AS rk "
                "FROM odds_observations WITH (INDEX(IX_odds_observations_latest)) "
                f"WHERE game_id IN ({id_marks}) "
                "AND quote_ts >= CONVERT(datetimeoffset(7), ?, 127) "
                "AND quote_ts <= CONVERT(datetimeoffset(7), ?, 127) "
                "AND ISNULL(is_live, 'false') <> 'true') "
                "SELECT o.observation_json FROM r "
                "JOIN odds_observations o ON o.observation_id = r.observation_id "
                "WHERE r.rk <= ? "
                "ORDER BY "
                + ("o.game_id, " if order_by_game else "")
                + "o.provider_timestamp_date, o.observation_id"
            )
        else:
            order = "provider_timestamp_date, observation_id"
            if order_by_game:
                order = f"{game_expr}, {order}"
            sql = f"SELECT observation_json FROM odds_observations {where} ORDER BY {order}"
        try:
            cursor.execute(sql, tuple(params))
        except Exception:
            if not reduced:
                raise
            # Never fail a board on the optimized path; fall back to the plain read.
            logger.exception("Reduced SQL observation query failed; using full read")
            yield from self.iter_between_utc(
                start_utc, end_utc, game_ids=game_ids, order_by_game=order_by_game
            )
            return
        if not reduced:
            for row in cursor:
                obs = OddsObservation.model_validate_json(row[0])
                if start <= obs.provider_timestamp_utc <= end:
                    yield obs
            return
        ranked = [row[0] for row in cursor]
        # The rank only sees rows whose typed columns are filled. A row left with
        # quote_ts NULL (fill raced a writer, failed, or predates the column) would
        # otherwise vanish from the board and card while still being the freshest
        # quote: the card then reports "two-sided market quote is missing" for games
        # the board still shows from older rows. Read those rows explicitly.
        untyped = self._untyped_rows(cursor, [str(i) for i in ids_params], dates)
        if untyped:
            logger.warning(
                "SQL observation read: %d rows with NULL quote_ts included for %d games",
                sum(len(v) for v in untyped.values()),
                len(untyped),
            )
        for raw in ranked:
            obs = OddsObservation.model_validate_json(raw)
            if order_by_game and obs.game_id in untyped:
                # Keep each game's rows contiguous for per-game consumers.
                for extra in untyped.pop(obs.game_id):
                    if start <= extra.provider_timestamp_utc <= end and not extra.is_live:
                        yield extra
            if start <= obs.provider_timestamp_utc <= end:
                yield obs
        for extras in untyped.values():
            for extra in extras:
                if start <= extra.provider_timestamp_utc <= end and not extra.is_live:
                    yield extra

    def _untyped_rows(
        self, cursor: Any, game_ids: list[str], dates: list[str]
    ) -> dict[str, list[OddsObservation]]:
        """Rows of these games/dates whose typed columns are still NULL (index seek)."""
        if not game_ids or not dates:
            return {}
        id_marks = ",".join("?" for _ in game_ids)
        date_marks = ",".join("?" for _ in dates)
        try:
            cursor.execute(
                "SELECT observation_json FROM odds_observations "
                f"WHERE game_id IN ({id_marks}) AND provider_timestamp_date IN ({date_marks}) "
                "AND quote_ts IS NULL ORDER BY observation_id",
                (*game_ids, *dates),
            )
            out: dict[str, list[OddsObservation]] = {}
            for row in cursor:
                obs = OddsObservation.model_validate_json(row[0])
                out.setdefault(obs.game_id, []).append(obs)
            return out
        except Exception:
            logger.warning("untyped observation read failed", exc_info=True)
            return {}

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
