"""Silver-layer storage for normalized pre-kickoff weather observations.

Each row is one forecast/observed hour for one venue. Rows are keyed by
``(venue_id, observed_at_utc, source_ref)`` so re-fetching the same window from the
provider appends a new provenance-linked row instead of overwriting the earlier one;
missingness and disagreement between fetches stay visible.
"""

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.domain.models import WeatherObservation


@dataclass(frozen=True, slots=True)
class WeatherWriteResult:
    inserted_count: int
    duplicate_count: int


class WeatherStore:
    def __init__(self, root: Path) -> None:
        self.path = root / "silver" / "weather_observations.sqlite3"

    def persist(
        self, observations: Iterable[WeatherObservation], *, ingested_at_utc: datetime
    ) -> WeatherWriteResult:
        if ingested_at_utc.tzinfo is None:
            raise ValueError("ingested_at_utc must be timezone-aware")
        ingested = ingested_at_utc.astimezone(UTC).isoformat()
        rows = tuple(observations)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            inserted_count = 0
            for observation in rows:
                if observation.observed_at_utc.tzinfo is None:
                    raise ValueError("weather observed_at_utc must be timezone-aware")
                stored_observation = observation.model_copy(
                    update={"ingested_at_utc": ingested_at_utc.astimezone(UTC)}
                )
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO weather_observations "
                    "(venue_id, observed_at_utc, source_ref, ingested_at_utc, observation_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        observation.venue_id,
                        observation.observed_at_utc.astimezone(UTC).isoformat(),
                        observation.source_ref,
                        ingested,
                        stored_observation.model_dump_json(),
                    ),
                )
                inserted_count += cursor.rowcount
            connection.commit()
        finally:
            connection.close()
        return WeatherWriteResult(
            inserted_count=inserted_count, duplicate_count=len(rows) - inserted_count
        )

    def all(self) -> tuple[WeatherObservation, ...]:
        """All rows, most recently ingested first (stable tie-break for downstream sorts)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT observation_json, ingested_at_utc FROM weather_observations "
                "ORDER BY ingested_at_utc DESC, venue_id, observed_at_utc"
            ).fetchall()
        finally:
            connection.close()
        observations: list[WeatherObservation] = []
        for payload_text, ingested_text in rows:
            payload = json.loads(payload_text)
            if not isinstance(payload, dict):
                raise ValueError("weather observation JSON must be an object")
            # Legacy rows predate the embedded field, but the SQLite availability column
            # was always persisted and is the authoritative timestamp.
            payload["ingested_at_utc"] = ingested_text
            observations.append(WeatherObservation.model_validate(payload))
        return tuple(observations)
    
    def get_for_venue_time_window(
        self, venue_id: str, start_utc: datetime, end_utc: datetime
    ) -> tuple[WeatherObservation, ...]:
        """Get weather observations for a venue within a time window."""
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("time window bounds must be timezone-aware")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            self._initialize(connection)
            rows = connection.execute(
                "SELECT observation_json, ingested_at_utc FROM weather_observations "
                "WHERE venue_id = ? AND observed_at_utc >= ? AND observed_at_utc <= ? "
                "ORDER BY observed_at_utc",
                (
                    venue_id,
                    start_utc.astimezone(UTC).isoformat(),
                    end_utc.astimezone(UTC).isoformat(),
                ),
            ).fetchall()
        finally:
            connection.close()
        observations: list[WeatherObservation] = []
        for payload_text, ingested_text in rows:
            payload = json.loads(payload_text)
            if not isinstance(payload, dict):
                raise ValueError("weather observation JSON must be an object")
            payload["ingested_at_utc"] = ingested_text
            observations.append(WeatherObservation.model_validate(payload))
        return tuple(observations)

    @staticmethod
    def _initialize(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS weather_observations ("
            "venue_id TEXT NOT NULL, "
            "observed_at_utc TEXT NOT NULL, "
            "source_ref TEXT NOT NULL, "
            "ingested_at_utc TEXT NOT NULL, "
            "observation_json TEXT NOT NULL, "
            "PRIMARY KEY (venue_id, observed_at_utc, source_ref))"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS weather_observations_by_venue "
            "ON weather_observations(venue_id, observed_at_utc)"
        )
