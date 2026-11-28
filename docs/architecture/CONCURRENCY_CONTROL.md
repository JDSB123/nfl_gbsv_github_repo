# Concurrency Control and Idempotency Architecture

**Updated:** 2026-10-11 UTC  
**Status:** Implemented

## Purpose

Prevent duplicate work when scheduled timers, manual triggers, and CI/CD runs overlap or fire concurrently. Ensures:
- Only one deployment, odds capture, or model pipeline runs at a time per scope
- Repeated triggers within the same window reuse existing results (idempotency)
- Explicit `force=true` override is logged to Application Insights
- Clear 409 Conflict or 200 with reused run_id responses

## Components

### 1. Deployment Pipeline Concurrency

**Location:** `.pipelines/nfl-gbsv-deploy.yml`

**Mechanisms:**
- **Azure DevOps Environment Lock:** The `nfl-gbsv-dev` environment enforces exclusive deployment approval. Multiple pipeline runs queue; only one deploys at a time.
- **Commit SHA Tag:** Before deploying, the pipeline checks the Function App's `DEPLOYMENT_COMMIT_SHA` setting. If it matches `$(Build.SourceVersion)`, the deployment is skipped (already deployed).
- **Deployment Metadata:** After successful deploy, tags the Function App with:
  - `DEPLOYMENT_COMMIT_SHA`: Git commit SHA
  - `DEPLOYMENT_BUILD_ID`: Azure Pipeline build ID
  - `DEPLOYMENT_TIME_UTC`: Deployment timestamp

**Duplicate Scenarios:**
- **CI-triggered + manual run:** Environment lock queues the second run. Commit check skips redundant deploy.
- **Batched CI runs:** Azure Pipelines `trigger.batch: true` coalesces rapid pushes. If a batchedCI run already deployed the newest SHA, subsequent manual runs skip.

**Implementation:**
```yaml
# Check deployed commit before provisioning
- task: AzureCLI@2
  name: check_deployed
  displayName: Check if commit already deployed
  ...
  # Set alreadyDeployed=true if current commit already live
  
# Skip deploy step if already deployed
- task: AzureCLI@2
  displayName: azd provision and deploy
  condition: ne(variables['check_deployed.alreadyDeployed'], 'true')
```

### 2. Distributed Locks (Azure Blob Leases)

**Location:** `src/gbsv_nfl/concurrency/locks.py`

**Mechanism:**
Uses Azure Blob Storage native lease API for atomic lock acquisition. A lease is an exclusive 15-60 second hold on a blob.

**Components:**
- `DistributedLock`: Context-manager-based lock using `BlobLeaseClient`
- `lock_scope_key()`: Generates unique scope identifiers (e.g., `odds-capture:2026:2026-10-11-14`)
- `lock_blob_name()`: Converts scope to valid blob path (`locks/odds-capture-2026-2026-10-11-14.lock`)

**Usage:**
```python
from gbsv_nfl.concurrency.locks import DistributedLock, lock_blob_name, lock_scope_key

scope = lock_scope_key("odds-capture", str(season), now.strftime("%Y-%m-%d-%H"))
blob_name = lock_blob_name(scope)
lock_client = container.get_blob_client(blob_name)

lock = DistributedLock(lock_client, scope, duration_seconds=300)
try:
    lock.acquire(wait=False)  # Raises LockAcquisitionError if held
    # ... perform capture ...
finally:
    lock.release()
```

**Lock Scopes:**
- **Odds capture:** `odds-capture:{season}:{YYYY-MM-DD-HH}` (hourly granularity)
- **Model pipeline:** `model-pipeline:{season}:{YYYY-MM-DD}` (daily granularity)
- **Board run:** `board-run:{season}:{YYYY-MM-DD-HH-mm-5min}` (5-minute windows)

**Behavior:**
- **Timer + manual trigger concurrently:** Second caller gets `LockAcquisitionError` → HTTP 409 Conflict
- **Timer finishes, manual trigger fires:** Lock available, manual proceeds
- **Lock expires (15-60s):** Lease auto-releases; stale holders can't corrupt next run

### 3. Idempotency Tracking

**Location:** `src/gbsv_nfl/concurrency/idempotency.py`

**Mechanism:**
Records completed operations in Azure Blob Storage under `idempotency/{operation}/{date}/{hash}.json`. Before executing, checks for existing record with matching key.

**Idempotency Key Components:**
```python
@dataclass
class IdempotencyKey:
    operation: str              # "odds-capture", "model-pipeline", "board-run"
    scope: str                  # Season or date range
    window_start_utc: datetime
    window_end_utc: datetime
    parameters_hash: str        # SHA256 of operation parameters
```

**Key Generators:**
- `odds_capture_key(season, capture_start_utc, capture_end_utc, region, max_events)`
- `model_pipeline_key(season, run_date, train_min_season, weather_limit)`
- `board_run_key(season, run_time, capture_limit)` — groups into 5-minute windows

**IdempotencyRecord:**
Stores:
- `run_id`: Original execution ID
- `started_utc`, `completed_utc`: Timestamps
- `success`: True/False
- `result_summary`: Captured event count, game IDs, etc.
- `error`: Error message if failed

**Usage:**
```python
from gbsv_nfl.concurrency.idempotency import IdempotencyTracker, odds_capture_key

tracker = IdempotencyTracker(container_client)

key = odds_capture_key(season, start, end, region, max_events)
existing = tracker.check_existing(key, force=False)

if existing:
    return {"status": "idempotent", "reused_run_id": existing.run_id, ...}

# Execute fresh capture
result = perform_capture(...)
record = IdempotencyRecord(key=key, run_id=..., success=True, result_summary=result)
tracker.record_completion(record)
```

**Behavior:**
- **Repeated trigger within same window:** Returns existing result from first run; no quota spent
- **force=true:** Bypasses idempotency check; logged to Application Insights as explicit override
- **Failed run:** Records failure in idempotency store; subsequent trigger can retry (hash changes if params differ)

### 4. Timer-Triggered Functions

**Location:** `src/gbsv_nfl/pipeline/timers.py`, `function_app.py`

**Odds Capture Timer:**
```python
@app.timer_trigger(schedule="0 */4 * * * *", ...)  # Every 4 hours
def odds_capture_timer(timer: func.TimerRequest):
    # 1. Acquire distributed lock (hourly scope)
    # 2. Check idempotency (daily window)
    # 3. If fresh, execute capture and record result
    # 4. Release lock
```

**Model Pipeline Timer:**
```python
@app.timer_trigger(schedule="0 0 3 * * 2,6", ...)  # 3 AM UTC Tue/Sat
def model_pipeline_timer(timer: func.TimerRequest):
    # 1. Acquire distributed lock (daily scope)
    # 2. Check idempotency (daily window)
    # 3. If fresh, run weekly pipeline and record
    # 4. Release lock
```

**Manual Trigger Endpoints:**
- `POST /api/odds/capture?season=2026&force=true`
- `POST /api/pipeline/model?season=2026&force=false`

**Responses:**
- **200 OK (fresh):** `{"status": "captured", "run_id": "...", "result": {...}}`
- **200 OK (idempotent):** `{"status": "idempotent", "reused_run_id": "...", "original_capture_utc": "...", "result": {...}}`
- **409 Conflict:** `{"error": "Capture already running", "lock_scope": "..."}`
- **503 Service Unavailable:** `{"error": "Prerequisites not met", "detail": "..."}`

## Scenarios

### Scenario 1: Timer Triggers While Manual Capture In Progress

1. Operator sends `POST /api/odds/capture` at 14:30 UTC
2. Manual handler acquires lock `odds-capture:2026:2026-10-11-14`
3. At 14:32, scheduled timer fires (every 4 hours)
4. Timer attempts to acquire same lock → `LockAcquisitionError`
5. Timer logs "Odds capture already running" and exits
6. Manual capture completes, releases lock
7. Next timer at 18:00 UTC acquires lock successfully

**Result:** No duplicate capture, no wasted quota.

### Scenario 2: Operator Triggers Twice in 5 Minutes

1. Operator sends `POST /api/odds/capture` at 15:00 UTC
2. Capture executes, records idempotency key `odds-capture:2026:2026-10-11T15:00:00:...:hash`
3. At 15:03, operator sends same request again
4. Idempotency check finds existing record from 15:00
5. Returns `{"status": "idempotent", "reused_run_id": "20261011T150000Z", ...}`
6. No new capture, quota preserved

**Result:** Second trigger gets first result instantly.

### Scenario 3: force=true Override

1. Timer captured odds at 16:00 UTC
2. At 16:30, operator needs fresh capture: `POST /api/odds/capture?force=true`
3. Idempotency check bypassed (logged to Application Insights)
4. Fresh capture executes
5. New idempotency record written (overwrites previous for this window)

**Result:** Explicit override succeeds; logged for audit.

### Scenario 4: Deployment During Deployment

1. PR merge triggers CI deployment at 10:00
2. At 10:05, operator manually runs deploy pipeline
3. Manual run queued by Azure DevOps environment lock
4. CI deployment completes, tags Function App with commit SHA
5. Manual run starts, checks `DEPLOYMENT_COMMIT_SHA`
6. SHA matches → deployment skipped
7. Smoke tests run against already-deployed app

**Result:** No redundant deploy, no service disruption.

### Scenario 5: Batched CI Runs

1. Two commits pushed to main 30 seconds apart
2. Azure Pipelines batches into one run (latest commit)
3. Deployment completes, tags Function App with latest SHA
4. No manual run queued
5. If operator manually runs deployment, commit check skips (already deployed)

**Result:** Single deployment for multiple commits.

## Testing

**Unit Tests:**
- `tests/unit/test_concurrency_locks.py`: Distributed lock acquisition, release, context manager, concurrent conflicts
- `tests/unit/test_concurrency_idempotency.py`: Key generation, record serialization, tracker cache, force bypass

**Integration Tests:**
- `tests/integration/test_concurrent_triggers.py`:
  - Timer + manual trigger concurrency
  - Repeated triggers within window
  - force=true bypass
  - Lock release on exception

**Manual Test Scenarios:**
1. Deploy pipeline twice with same commit → second skips
2. Timer + manual odds capture → 409 Conflict
3. Repeat manual capture within 1 hour → idempotent 200
4. `force=true` manual capture → fresh execution

## Observability

**Application Insights Logging:**
- Lock acquisition/release: `scope`, `lease_id`, `attempt` count
- Idempotency hits: `operation`, `run_id`, `reused_run_id`
- force=true overrides: Logged at WARNING level with initiator timestamp
- Lock acquisition failures: `LockAcquisitionError` with scope and reason

**Queries:**
```kusto
// Idempotency hits (quota saved)
traces
| where message contains "Idempotency hit"
| project timestamp, operation, run_id, reused_run_id

// Lock conflicts (concurrent attempts)
traces
| where message contains "Lock already held" or message contains "already running"
| project timestamp, scope, error

// force=true overrides (explicit bypasses)
traces
| where message contains "force=true"
| project timestamp, operation, season, initiated_utc
```

## Failure Modes

### Lock Client Unavailable
- **Cause:** Blob storage connection string missing or network failure
- **Behavior:** Logs warning, proceeds without lock (local dev mode)
- **Risk:** Concurrent runs possible in degraded state
- **Mitigation:** Alert on blob storage connection errors

### Lease Expiration During Long Run
- **Cause:** Capture/pipeline takes > 60 seconds (lease max)
- **Behavior:** Lock auto-releases; another process can start
- **Risk:** Two concurrent runs briefly
- **Mitigation:** Set lease duration to upper bound (60s for capture, 3600s for pipeline)

### Idempotency Record Write Failure
- **Cause:** Blob upload fails after successful capture
- **Behavior:** Capture succeeds but not recorded; next trigger re-executes
- **Risk:** Duplicate capture quota spent once
- **Mitigation:** Local filesystem fallback writes record; subsequent triggers read from cache

### force=true Abuse
- **Cause:** Operator repeatedly overrides idempotency
- **Behavior:** Multiple captures in short window, quota exhausted
- **Risk:** Quota depletion, cost overrun
- **Mitigation:** Application Insights alert on > 3 force=true in 1 hour

## Rollout Plan

**Phase 1 (This PR):**
- Deploy pipeline commit check
- Distributed locks for odds capture and model pipeline
- Idempotency tracking for odds capture
- Timer-triggered odds capture (4-hour schedule)
- Manual trigger endpoints with idempotency

**Phase 2 (Future PR):**
- Model pipeline idempotent execution
- Board run idempotency (5-minute windows)
- Production environment deployment with separate lock scopes

**Phase 3 (Observability):**
- Application Insights dashboard for concurrency metrics
- Alerts on lock acquisition failures (> 5 in 15 min)
- Alerts on force=true overrides (> 3 in 1 hour)

## References

- **Azure Blob Lease Docs:** https://learn.microsoft.com/en-us/rest/api/storageservices/lease-blob
- **Azure Pipelines Environments:** https://learn.microsoft.com/en-us/azure/devops/pipelines/process/environments
- **Idempotency Pattern:** https://learn.microsoft.com/en-us/azure/architecture/patterns/idempotent-message-processing

## Decision Records

**ADR-001:** Use Azure Blob Storage leases instead of Redis/Cosmos for locks
- **Rationale:** Already using blob storage for data; no additional service cost; native atomic operations
- **Trade-off:** 60-second lease max (acceptable for our use cases)

**ADR-002:** Idempotency windows: hourly for odds, daily for pipeline, 5-min for board
- **Rationale:** Odds change frequently (hourly refresh OK); pipeline is expensive (daily max); board is cheap (allow more frequent refresh)
- **Trade-off:** Parameters must be stable within window; param changes invalidate idempotency

**ADR-003:** force=true logged at WARNING level, not ERROR
- **Rationale:** Explicit operator override is not an error; legitimate use case for backfills/corrections
- **Trade-off:** Requires separate alert threshold to detect abuse
