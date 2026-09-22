"""Silver-layer storage for normalized odds observations."""

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gbsv_nfl.domain.models import OddsObservation


@dataclass(frozen=True, slots=True)
class ObservationWriteResult:
    inserted_count: int
    duplicate_count: int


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
