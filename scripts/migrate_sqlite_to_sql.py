"""One-time migration script to copy observation data from SQLite blob to Azure SQL.

Usage:
    python -m scripts.migrate_sqlite_to_sql [--dry-run] [--batch-size N]

Verification:
    - Row count parity per table
    - Sample checksum validation (10 random observations)
    - Reports any mismatches

Requires:
    - STORE_BACKEND=sql (for SQL connection details)
    - Blob storage configured (to download SQLite file)
"""

from __future__ import annotations

import hashlib
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import typer

from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import open_container
from gbsv_nfl.storage.observations import ObservationStore as SqliteObservationStore
from gbsv_nfl.storage.sql_observations import SqlObservationStore

app = typer.Typer()
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MigrationResult:
    observations_count: int
    dropped_quotes_count: int
    sample_checksums_match: bool
    parity_check_passed: bool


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


def compute_checksum(json_str: str) -> str:
    """Compute SHA256 checksum of JSON observation."""
    return hashlib.sha256(json_str.encode("utf-8")).hexdigest()[:16]


def migrate_data(
    sqlite_store: SqliteObservationStore,
    sql_store: SqlObservationStore,
    *,
    batch_size: int = 1000,
    dry_run: bool = False,
) -> MigrationResult:
    """Migrate all observations and dropped quotes from SQLite to SQL."""
    
    # Initialize SQL schema
    if not dry_run:
        sql_store.initialize_schema()
        logger.info("SQL schema initialized")
    
    # Migrate observations
    all_observations = sqlite_store.all()
    logger.info("Found %d observations in SQLite", len(all_observations))
    
    if not dry_run:
        # Batch insert
        for i in range(0, len(all_observations), batch_size):
            batch = all_observations[i : i + batch_size]
            result = sql_store.persist(batch)
            logger.info(
                "Migrated batch %d-%d: inserted=%d, duplicates=%d",
                i,
                min(i + batch_size, len(all_observations)),
                result.inserted_count,
                result.duplicate_count,
            )
    
    # Migrate dropped quotes
    all_dropped = sqlite_store.dropped_quotes()
    logger.info("Found %d dropped quotes in SQLite", len(all_dropped))
    
    if not dry_run:
        # Batch insert
        for i in range(0, len(all_dropped), batch_size):
            dropped_batch = all_dropped[i : i + batch_size]
            inserted, duplicates = sql_store.persist_dropped(dropped_batch)
            logger.info(
                "Migrated dropped batch %d-%d: inserted=%d, duplicates=%d",
                i,
                min(i + batch_size, len(all_dropped)),
                inserted,
                duplicates,
            )
    
    # Verification: row count parity
    if not dry_run:
        sql_observations = sql_store.all()
        sql_dropped = sql_store.dropped_quotes()
        
        observations_match = len(sql_observations) == len(all_observations)
        dropped_match = len(sql_dropped) == len(all_dropped)
        
        logger.info(
            "Row count parity: observations=%s (%d SQLite, %d SQL), dropped=%s (%d SQLite, %d SQL)",
            "✓" if observations_match else "✗",
            len(all_observations),
            len(sql_observations),
            "✓" if dropped_match else "✗",
            len(all_dropped),
            len(sql_dropped),
        )
        
        # Sample checksum validation
        sample_size = min(10, len(all_observations))
        if sample_size > 0:
            sample_indices = random.sample(range(len(all_observations)), sample_size)
            checksums_match = True
            
            for idx in sample_indices:
                sqlite_obs = all_observations[idx]
                sqlite_checksum = compute_checksum(sqlite_obs.model_dump_json())
                
                # Find matching observation in SQL
                sql_matching = [
                    obs
                    for obs in sql_observations
                    if obs.observation_id == sqlite_obs.observation_id
                ]
                
                if not sql_matching:
                    logger.error(
                        "Sample validation failed: observation_id=%s not found in SQL",
                        sqlite_obs.observation_id,
                    )
                    checksums_match = False
                    continue
                
                sql_checksum = compute_checksum(sql_matching[0].model_dump_json())
                
                if sqlite_checksum != sql_checksum:
                    logger.error(
                        "Sample validation failed: checksum mismatch for observation_id=%s",
                        sqlite_obs.observation_id,
                    )
                    checksums_match = False
            
            if checksums_match:
                logger.info("Sample checksum validation: ✓ (checked %d samples)", sample_size)
            else:
                logger.error("Sample checksum validation: ✗")
        else:
            checksums_match = True
            logger.info("Sample checksum validation: skipped (no observations)")
        
        parity_check_passed = observations_match and dropped_match and checksums_match
        
        return MigrationResult(
            observations_count=len(all_observations),
            dropped_quotes_count=len(all_dropped),
            sample_checksums_match=checksums_match,
            parity_check_passed=parity_check_passed,
        )
    
    return MigrationResult(
        observations_count=len(all_observations),
        dropped_quotes_count=len(all_dropped),
        sample_checksums_match=True,
        parity_check_passed=True,
    )


@app.command()
def main(
    dry_run: bool = typer.Option(False, help="Preview migration without writing to SQL"),
    batch_size: int = typer.Option(1000, help="Batch size for bulk inserts"),
    allow_after_retention: bool = typer.Option(
        False,
        help="Migrate even after an odds retention purge (re-inserts purged rows)",
    ),
) -> None:
    """Migrate observation data from SQLite blob to Azure SQL."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    logger.info("Starting SQLite → SQL migration (dry_run=%s)", dry_run)
    
    settings = Settings()
    
    # Validate SQL configuration
    if not settings.sql_server_name or not settings.sql_database_name:
        logger.error(
            "SQL server/database not configured; set SQL_SERVER_NAME and SQL_DATABASE_NAME"
        )
        raise typer.Exit(1)
    
    if not dry_run and not allow_after_retention:
        # Re-migrating the frozen SQLite snapshot would re-insert rows the odds retention
        # archived and deleted (docs/runbooks/ODDS_RETENTION.md). Fails closed.
        from gbsv_nfl.storage.blob_sync import open_container
        from gbsv_nfl.storage.odds_retention import migration_blocked_reason

        try:
            container = open_container()
        except Exception:
            container = None
        blocked = migration_blocked_reason(container)
        if blocked:
            logger.error("Refusing to migrate: %s (see --allow-after-retention)", blocked)
            raise typer.Exit(1)

    logger.info(
        "Target SQL: server=%s, database=%s",
        settings.sql_server_name,
        settings.sql_database_name,
    )
    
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
    
    # Run migration
    try:
        result = migrate_data(sqlite_store, sql_store, batch_size=batch_size, dry_run=dry_run)
    except Exception as error:
        logger.error("Migration failed: %s", error, exc_info=True)
        raise typer.Exit(1) from error
    finally:
        sql_store.close()
    
    # Report results
    logger.info("=" * 60)
    logger.info("Migration complete")
    logger.info("  Observations migrated: %d", result.observations_count)
    logger.info("  Dropped quotes migrated: %d", result.dropped_quotes_count)
    
    if not dry_run:
        logger.info("  Sample checksums match: %s", "✓" if result.sample_checksums_match else "✗")
        logger.info("  Parity check passed: %s", "✓" if result.parity_check_passed else "✗")
        
        if not result.parity_check_passed:
            logger.error("Parity check failed; manual investigation required")
            raise typer.Exit(1)
        
        logger.info("✓ Migration verified successfully")
    else:
        logger.info("  (dry-run mode: no data written to SQL)")
    
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
