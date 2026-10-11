"""Silver-layer storage for normalized odds observations."""

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gbsv_nfl.domain.models import DroppedQuote, OddsObservation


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

    def between_utc(self, start_utc: datetime, end_utc: datetime) -> tuple[OddsObservation, ...]:
        """Observations with ``start_utc <= provider_timestamp_utc <= end_utc``.

        Both bounds are explicit; no date is inferred from the current clock.
        """
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("between_utc requires timezone-aware bounds")
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        if end < start:
            raise ValueError("between_utc requires start_utc <= end_utc")
        dates: list[str] = []
        cursor = start.date()
        while cursor <= end.date():
            dates.append(cursor.isoformat())
            cursor += timedelta(days=1)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            placeholders = ",".join("?" for _ in dates)
            rows = connection.execute(
                "SELECT observation_json FROM odds_observations "
                f"WHERE provider_timestamp_date IN ({placeholders}) "
                "ORDER BY provider_timestamp_date, observation_id",
                tuple(dates),
            ).fetchall()
        finally:
            connection.close()
        parsed = (OddsObservation.model_validate_json(row[0]) for row in rows)
        return tuple(obs for obs in parsed if start <= obs.provider_timestamp_utc <= end)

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
