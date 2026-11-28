# NFL Observation Store SQL Migration Plan

## Overview

Migrate from SQLite-in-Blob (186 MB, last-writer-wins) to Azure SQL Database serverless with dual-write verification.

## Prerequisites

- Azure SQL logical server (new resource; none exists for NFL)
- SQL Database: `GP_S_Gen5` tier, 1 vCore, free tier (`useFreeLimit=true`)
- Function App managed identity granted DB user role
- Entra-only authentication (no SQL logins)

## Infrastructure Changes

### New Resources (infra/resources.bicep)

```bicep
resource sqlServer 'Microsoft.Sql/servers@2023-08-01-preview'
  - Name: azsql{resourceToken}
  - Location: Central US
  - Entra-only authentication
  - Public network access (Azure services allowed via firewall rule)
  - Admin: Function App managed identity

resource sqlDatabase 'Microsoft.Sql/servers/databases@2023-08-01-preview'
  - Name: gbsv-nfl-observations
  - SKU: GP_S_Gen5 (General Purpose Serverless Gen5)
  - Capacity: 1 vCore
  - Max size: 32 GB
  - useFreeLimit: true
  - freeLimitExhaustionBehavior: AutoPause
  - Zone redundancy: false (cost optimization)
  - Backup redundancy: Local
```

### Key Vault Secrets

- `sql-server-name`: FQDN of SQL server (e.g., `azsql{token}.database.windows.net`)
- `sql-database-name`: Database name (`gbsv-nfl-observations`)

### App Settings

- `STORE_BACKEND`: `sqlite` (default) | `dual` | `sql`
- `SQL_SERVER_NAME`: Key Vault reference
- `SQL_DATABASE_NAME`: Key Vault reference

## Storage Backend Abstraction

### Unified Interface (`observation_store.py`)

```python
def create_observation_store(
    data_dir: Path,
    *,
    settings: Settings | None = None,
) -> ObservationStoreProtocol:
    """Factory returns SQLite, SQL, or Dual-write store based on settings."""
```

### Dual-Write Implementation

```python
class DualWriteObservationStore:
    """Writes to both SQLite (primary) and SQL (secondary).
    
    Read operations use SQLite (current behavior).
    SQL write failures are logged but don't block SQLite writes.
    """
```

### SQL Backend (`sql_observations.py`)

- Entra-authenticated connection via managed identity
- Schema auto-initialization (idempotent `MERGE` upserts)
- Tables:
  - `odds_observations`: observation_id (PK), provider_timestamp_date, observation_json
  - `dropped_quotes`: dropped_quote_id (PK), game_id, reason, provider_timestamp_date, dropped_json
- Indexes:
  - `IX_odds_observations_timestamp_date`
  - `IX_dropped_quotes_game_id`

## Migration Procedure

### Phase 1: Deploy Infrastructure (Owner Approval Required)

**Action:** Owner reviews and approves Bicep changes

```bash
# Preview changes
az deployment group what-if \
  --resource-group nfl_gbsv_v1.26_az_rg \
  --template-file infra/main.bicep \
  --parameters environmentName=nfl-gbsv-prod

# Deploy (after approval)
az deployment group create \
  --resource-group nfl_gbsv_v1.26_az_rg \
  --template-file infra/main.bicep \
  --parameters environmentName=nfl-gbsv-prod
```

**New resources created:**
- SQL logical server: `azsql{resourceToken}`
- SQL database: `gbsv-nfl-observations`
- Key Vault secrets: `sql-server-name`, `sql-database-name`
- Firewall rule: `AllowAllWindowsAzureIps`

**Cost:** Free tier (up to 32 GB); auto-pauses after inactivity

### Phase 2: One-Time Data Copy

**Script:** `scripts/migrate_sqlite_to_sql.py`

```bash
# Dry-run preview
python -m scripts.migrate_sqlite_to_sql --dry-run

# Actual migration
python -m scripts.migrate_sqlite_to_sql
```

**Verification:**
- Row count parity (observations + dropped_quotes)
- Sample checksum validation (10 random observations)
- Fails loudly on mismatch

**Duration:** ~5 min for 186 MB (estimated)

### Phase 3: Dual-Write (Flag-Gated)

**Action:** Set `STORE_BACKEND=dual` in App Settings

```bash
az functionapp config appsettings set \
  --name azfnw4mvyt43ca5us \
  --resource-group nfl_gbsv_v1.26_az_rg \
  --settings STORE_BACKEND=dual
```

**Behavior:**
- All writes go to **both** SQLite and SQL
- Reads come from SQLite (current behavior)
- SQL write failures are logged but don't fail the operation

**Monitoring:**
```bash
# Run parity check job daily
python -m scripts.check_store_parity
```

**Duration:** Run dual-write for **N days** (recommend 7–14 days)

### Phase 4: Cutover to SQL (Owner Approval Required)

**Conditions for cutover:**
1. Dual-write ran successfully for N days
2. Parity check job reports green (no mismatches)
3. Owner approves SQL-only mode

**Action:** Set `STORE_BACKEND=sql`

```bash
az functionapp config appsettings set \
  --name azfnw4mvyt43ca5us \
  --resource-group nfl_gbsv_v1.26_az_rg \
  --settings STORE_BACKEND=sql
```

**Post-cutover:**
- SQLite blob is read-only (archive)
- All reads/writes use SQL
- Blob lock mechanism still applies (prevents concurrent SQL writes)

### Phase 5: Archive SQLite (Optional)

After 30 days of stable SQL-only operation, optionally:

1. Move `silver/odds_observations.sqlite3` to `archive/` prefix
2. Update code to remove SQLite dependency
3. Remove `ObservationStore` (SQLite) class

## Rollback Plan

### If Parity Check Fails During Dual-Write

```bash
# Revert to SQLite-only
az functionapp config appsettings set \
  --name azfnw4mvyt43ca5us \
  --resource-group nfl_gbsv_v1.26_az_rg \
  --settings STORE_BACKEND=sqlite
```

SQLite continues to work; investigate SQL discrepancies offline.

### If Issues After SQL Cutover

```bash
# Emergency rollback to SQLite
az functionapp config appsettings set \
  --name azfnw4mvyt43ca5us \
  --resource-group nfl_gbsv_v1.26_az_rg \
  --settings STORE_BACKEND=sqlite

# Restore SQLite blob from version history (blob versioning enabled)
```

Recent data may be in SQL only; use migration script in reverse to backfill.

## Verification Commands

```bash
# Check SQLite store size
az storage blob show \
  --account-name azstw4mvyt43ca5us \
  --container-name gbsv-nfl-data \
  --name silver/odds_observations.sqlite3 \
  --query properties.contentLength

# Check SQL database size
az sql db show \
  --name gbsv-nfl-observations \
  --server azsql{resourceToken} \
  --resource-group nfl_gbsv_v1.26_az_rg \
  --query currentServiceObjectiveName

# Run parity check
python -m scripts.check_store_parity --sample-size 100 --date-range-days 7
```

## Risk Assessment

**Low Risk:**
- Dual-write provides safety net (SQLite remains source of truth)
- Parity check detects discrepancies before cutover
- Blob versioning enables rollback
- SQL free tier has no cost impact

**Owner Approval Required:**
1. Deploy SQL server (new resource, no existing NFL SQL)
2. Cutover to SQL-only mode (after dual-write validation)

## Cost Impact

**SQL Database:**
- Free tier: 32 GB storage, 100,000 vCore-seconds/month
- Current SQLite: 186 MB (well under free tier limit)
- Auto-pause after inactivity (no compute cost when idle)

**Estimated monthly cost:** $0 (free tier)

## Dependencies

**Python packages:**
- `pyodbc>=5.2` (Azure SQL driver)
- `azure-identity>=1.19` (managed identity authentication)

**System dependencies:**
- ODBC Driver 18 for SQL Server (available in Azure Functions runtime)

## Success Criteria

- ✓ SQL server and database deployed
- ✓ One-time migration completed with parity validation
- ✓ Dual-write runs for N days without errors
- ✓ Parity check passes (row counts + sample checksums match)
- ✓ Owner approves cutover
- ✓ SQL-only mode stable for 7 days
