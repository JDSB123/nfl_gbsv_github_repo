"""Parity check job for dual-write observation stores.

Compares SQLite and SQL stores to detect discrepancies during dual-write phase.

Usage:
    python -m scripts.check_store_parity [--sample-size N] [--date-range-days N]

Reports:
    - Row count comparison per table
    - Sample data integrity checks
    - Recent observation consistency (last N days)
"""

from __future__ import annotations

import hashlib
import logging
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import typer

from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import open_container
from gbsv_nfl.storage.observations import ObservationStore as SqliteObservationStore
from gbsv_nfl.storage.sql_observations import SqlObservationStore

app = typer.Typer()
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParityCheckResult:
    observations_count_match: bool
    dropped_quotes_count_match: bool
    sample_integrity_passed: bool
    recent_data_consistent: bool
    
    sqlite_observations_count: int
    sql_observations_count: int
    sqlite_dropped_count: int
    sql_dropped_count: int
    
    sample_mismatches: list[str]
    recent_mismatches: list[str]
    
    @property
    def all_checks_passed(self) -> bool:
        return (
            self.observations_count_match
            and self.dropped_quotes_count_match
            and self.sample_integrity_passed
            and self.recent_data_consistent
        )


def compute_checksum(json_str: str) -> str:
    """Compute SHA256 checksum of JSON observation."""
    return hashlib.sha256(json_str.encode("utf-8")).hexdigest()[:16]


def download_sqlite_store(data_dir: Path) -> Path:
    """Download SQLite observation store from blob storage."""
    container = open_container()
    if container is None:
        raise RuntimeError("Blob persistence not configured")
    
    store_blob_name = "silver/odds_observations.sqlite3"
    payload = container.download_blob(store_blob_name)
    
    if payload is None:
        raise RuntimeError(f"SQLite store blob not found: {store_blob_name}")
    
    local_path = data_dir / store_blob_name
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(payload)
    
    logger.info("Downloaded SQLite store: %d bytes", len(payload))
    return local_path


def check_parity(
    sqlite_store: SqliteObservationStore,
    sql_store: SqlObservationStore,
    *,
    sample_size: int = 100,
    date_range_days: int = 7,
) -> ParityCheckResult:
    """Check parity between SQLite and SQL stores."""
    
    sample_mismatches: list[str] = []
    recent_mismatches: list[str] = []
    
    # Row count checks
    sqlite_observations = sqlite_store.all()
    sql_observations = sql_store.all()
    sqlite_dropped = sqlite_store.dropped_quotes()
    sql_dropped = sql_store.dropped_quotes()
    
    observations_count_match = len(sqlite_observations) == len(sql_observations)
    dropped_quotes_count_match = len(sqlite_dropped) == len(sql_dropped)
    
    logger.info(
        "Row counts: observations=%s (%d SQLite, %d SQL), dropped=%s (%d SQLite, %d SQL)",
        "✓" if observations_count_match else "✗",
        len(sqlite_observations),
        len(sql_observations),
        "✓" if dropped_quotes_count_match else "✗",
        len(sqlite_dropped),
        len(sql_dropped),
    )
    
    # Sample integrity check
    sample_size_actual = min(sample_size, len(sqlite_observations))
    sample_integrity_passed = True
    
    if sample_size_actual > 0:
        sample_indices = random.sample(range(len(sqlite_observations)), sample_size_actual)
        
        for idx in sample_indices:
            sqlite_obs = sqlite_observations[idx]
            sqlite_checksum = compute_checksum(sqlite_obs.model_dump_json())
            
            sql_matching = [
                obs
                for obs in sql_observations
                if obs.observation_id == sqlite_obs.observation_id
            ]
            
            if not sql_matching:
                msg = f"observation_id={sqlite_obs.observation_id} not found in SQL"
                sample_mismatches.append(msg)
                sample_integrity_passed = False
                continue
            
            sql_checksum = compute_checksum(sql_matching[0].model_dump_json())
            
            if sqlite_checksum != sql_checksum:
                msg = f"observation_id={sqlite_obs.observation_id} checksum mismatch"
                sample_mismatches.append(msg)
                sample_integrity_passed = False
        
        logger.info(
            "Sample integrity: %s (checked %d samples, %d mismatches)",
            "✓" if sample_integrity_passed else "✗",
            sample_size_actual,
            len(sample_mismatches),
        )
    
    # Recent data consistency check (last N days)
    now = datetime.now(UTC)
    start_date = now - timedelta(days=date_range_days)
    
    sqlite_recent = sqlite_store.between_utc(start_date, now)
    sql_recent = sql_store.between_utc(start_date, now)
    
    recent_data_consistent = len(sqlite_recent) == len(sql_recent)
    
    if not recent_data_consistent:
        msg = f"Recent observations count mismatch (last {date_range_days} days)"
        recent_mismatches.append(msg)
    
    logger.info(
        "Recent data (%d days): %s (%d SQLite, %d SQL)",
        date_range_days,
        "✓" if recent_data_consistent else "✗",
        len(sqlite_recent),
        len(sql_recent),
    )
    
    return ParityCheckResult(
        observations_count_match=observations_count_match,
        dropped_quotes_count_match=dropped_quotes_count_match,
        sample_integrity_passed=sample_integrity_passed,
        recent_data_consistent=recent_data_consistent,
        sqlite_observations_count=len(sqlite_observations),
        sql_observations_count=len(sql_observations),
        sqlite_dropped_count=len(sqlite_dropped),
        sql_dropped_count=len(sql_dropped),
        sample_mismatches=sample_mismatches,
        recent_mismatches=recent_mismatches,
    )


@app.command()
def main(
    sample_size: int = typer.Option(100, help="Number of random samples to validate"),
    date_range_days: int = typer.Option(7, help="Recent data window in days"),
) -> None:
    """Check parity between SQLite and SQL observation stores."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    logger.info("Starting store parity check")
    
    settings = Settings()
    
    # Validate SQL configuration
    if not settings.sql_server_name or not settings.sql_database_name:
        logger.error("SQL server/database not configured")
        raise typer.Exit(1)
    
    # Download SQLite store
    data_dir = settings.gbsv_nfl_data_dir
    try:
        download_sqlite_store(data_dir)
    except Exception as error:
        logger.error("Failed to download SQLite store: %s", error, exc_info=True)
        raise typer.Exit(1) from error
    
    # Create stores
    sqlite_store = SqliteObservationStore(data_dir)
    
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
    
    # Run parity check
    try:
        result = check_parity(
            sqlite_store,
            sql_store,
            sample_size=sample_size,
            date_range_days=date_range_days,
        )
    except Exception as error:
        logger.error("Parity check failed: %s", error, exc_info=True)
        raise typer.Exit(1) from error
    finally:
        sql_store.close()
    
    # Report results
    logger.info("=" * 60)
    logger.info("Parity check complete")
    logger.info("  Row count match: %s", "✓" if result.observations_count_match else "✗")
    logger.info("  Dropped quotes match: %s", "✓" if result.dropped_quotes_count_match else "✗")
    logger.info("  Sample integrity: %s", "✓" if result.sample_integrity_passed else "✗")
    logger.info("  Recent data consistent: %s", "✓" if result.recent_data_consistent else "✗")
    
    if result.sample_mismatches:
        logger.warning("Sample mismatches detected:")
        for mismatch in result.sample_mismatches[:10]:  # Show first 10
            logger.warning("  - %s", mismatch)
    
    if result.recent_mismatches:
        logger.warning("Recent data mismatches detected:")
        for mismatch in result.recent_mismatches:
            logger.warning("  - %s", mismatch)
    
    if result.all_checks_passed:
        logger.info("✓ All parity checks passed")
    else:
        logger.error("✗ Parity checks failed; investigation required")
        raise typer.Exit(1)
    
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
