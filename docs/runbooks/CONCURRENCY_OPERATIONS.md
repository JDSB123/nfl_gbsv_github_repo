# Concurrency Control Operations Runbook

**Updated:** 2026-10-11 UTC

## Purpose

Operational procedures for monitoring, troubleshooting, and managing concurrent execution of deployments, odds capture, and model pipelines.

## Normal Operations

### Scheduled Timer Execution

**Odds Capture Timer:**
- **Schedule:** Every 4 hours (00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC)
- **Duration:** ~30-90 seconds
- **Quota Cost:** 1-5 Odds API requests (depending on upcoming games)

**Expected Log Sequence:**
```
1. "Odds capture timer triggered: schedule_status=..., past_due=False"
2. "Acquired lock: scope=odds-capture:2026:2026-10-11-14, lease_id=..."
3. "Idempotency miss: operation=odds-capture" (first run in window)
4. "Starting odds capture: run_id=..., season=2026, max_events=..."
5. "Odds capture complete: run_id=..., events=5, observations=75"
6. "Recorded idempotency: operation=odds-capture, run_id=..."
7. "Released lock: scope=odds-capture:2026:2026-10-11-14"
```

**Idempotent Run (Repeated Timer):**
```
1. "Odds capture timer triggered"
2. "Acquired lock: scope=..."
3. "Idempotency hit (blob): operation=odds-capture, run_id=previous-run"
4. "Odds capture skipped: reusing prior result"
5. "Released lock"
```

**Model Pipeline Timer:**
- **Schedule:** 3 AM UTC on Tuesday and Saturday
- **Duration:** ~10-30 minutes (full pipeline)
- **Quota Cost:** Weather API calls for upcoming games

### Manual Trigger Execution

**Successful Fresh Capture:**
```bash
curl -X POST \
  -H "x-functions-key: $FUNCTION_KEY" \
  "https://azfnw4mvyt43ca5us.azurewebsites.net/api/odds/capture?season=2026"
```

**Response:**
```json
{
  "status": "captured",
  "run_id": "20261011T153000Z",
  "result": {
    "captured_event_count": 8,
    "game_ids": ["game-1", "game-2", ...],
    "observation_count": 120
  }
}
```

**Idempotent (Repeated Trigger):**
```json
{
  "status": "idempotent",
  "reused_run_id": "20261011T150000Z",
  "original_capture_utc": "2026-10-11T15:05:32Z",
  "result": {
    "captured_event_count": 8,
    ...
  }
}
```

**Lock Held (Concurrent Execution):**
```json
{
  "error": "Capture already running",
  "message": "Another odds capture is in progress for this window",
  "lock_scope": "odds-capture:2026:2026-10-11-15"
}
```
**HTTP Status:** 409 Conflict

### Deployment Concurrency

**Normal CI Deployment:**
```
1. PR merged to main
2. azure-pipelines.yml triggers
3. Build stage completes
4. Deploy stage checks DEPLOYMENT_COMMIT_SHA
5. SHA differs → deployment proceeds
6. Function App updated with new SHA tag
7. Smoke tests pass
```

**Duplicate Deployment (Same Commit):**
```
1. Manual pipeline run queued
2. CI deployment completes first
3. Manual run starts, checks DEPLOYMENT_COMMIT_SHA
4. SHA matches → "Deployment skipped: commit already deployed"
5. Smoke tests run against existing deployment
```

## Monitoring

### Application Insights Queries

**Idempotency Rate (Quota Savings):**
```kusto
traces
| where timestamp > ago(24h)
| where message contains "Idempotency hit" or message contains "Idempotency miss"
| summarize 
    hits = countif(message contains "hit"),
    misses = countif(message contains "miss"),
    hit_rate = round(100.0 * countif(message contains "hit") / count(), 2)
| project hit_rate, hits, misses, total = hits + misses
```

**Lock Conflicts (Concurrent Attempts):**
```kusto
traces
| where timestamp > ago(1h)
| where message contains "Lock already held" or message contains "already running"
| project timestamp, scope = extract(@"scope=([^,]+)", 1, message), message
| order by timestamp desc
```

**force=true Overrides:**
```kusto
traces
| where timestamp > ago(24h)
| where message contains "force=true"
| project timestamp, 
    operation = extract(@"operation=([^,]+)", 1, message),
    season = extract(@"season=(\d+)", 1, message),
    initiated_utc
| order by timestamp desc
```

**Lock Lease Durations:**
```kusto
traces
| where message contains "Acquired lock" or message contains "Released lock"
| extend 
    event_type = iff(message contains "Acquired", "acquired", "released"),
    scope = extract(@"scope=([^,]+)", 1, message),
    lease_id = extract(@"lease_id=([^,]+)", 1, message)
| order by timestamp asc
| extend duration_sec = iff(event_type == "released", prev(timestamp) - timestamp, 0)
| where event_type == "released"
| summarize avg_duration_sec = avg(duration_sec), max_duration_sec = max(duration_sec) by scope
```

### Key Metrics

**Target SLIs:**
- **Idempotency hit rate:** > 50% (manual triggers reuse timer results)
- **Lock conflicts:** < 5 per day (rare concurrent attempts)
- **force=true overrides:** < 3 per day (infrequent explicit bypasses)
- **Deployment skips:** > 80% of manual runs (most commits already deployed)

**Alerts:**
- **Lock acquisition failures:** > 5 in 15 minutes → investigate lock lease expiration or blob storage availability
- **Excessive force=true:** > 3 in 1 hour → operator may be bypassing idempotency incorrectly
- **Zero idempotency hits for 6 hours:** Timers may be disabled or failing silently

## Troubleshooting

### Problem: Timer Doesn't Fire

**Symptoms:**
- No "timer triggered" logs in last 4+ hours
- Odds data stale (> 8 hours old)

**Diagnosis:**
```bash
# Check Function App timer status
az functionapp list-functions \
  -g nfl_gbsv_v1.26_az_rg \
  -n azfnw4mvyt43ca5us \
  --query "[?name=='odds_capture_timer'].{name:name, status:status}"
```

**Resolution:**
1. Check Function App is running: `az functionapp show ... --query state`
2. Verify timer trigger enabled in `function_app.py` (not commented out)
3. Check Application Insights for timer errors: `exceptions | where timestamp > ago(24h)`
4. Restart Function App if host is unhealthy: `az functionapp restart ...`
5. Manual trigger as workaround: `POST /api/odds/capture`

### Problem: Lock Always Held (Cannot Acquire)

**Symptoms:**
- All manual triggers return 409 Conflict
- "Lock already held" for > 10 minutes

**Diagnosis:**
```bash
# Check blob lease status
az storage blob show \
  --account-name azstw4mvyt43ca5us \
  --container-name gbsv-nfl-data \
  --name locks/odds-capture-2026-2026-10-11-15.lock \
  --query "{leaseState:properties.lease.state, leaseDuration:properties.lease.duration}"
```

**Resolution:**
1. **If lease state is "leased":**
   - Wait for lease expiration (max 60 seconds for odds capture)
   - If stuck > 5 minutes, break lease manually:
     ```bash
     az storage blob lease break \
       --account-name azstw4mvyt43ca5us \
       --container-name gbsv-nfl-data \
       --blob-name locks/odds-capture-2026-2026-10-11-15.lock
     ```
2. **If lease state is "available":**
   - Lock acquisition error is transient; retry immediately
3. **If blob doesn't exist:**
   - Blob storage connectivity issue; check Function App managed identity RBAC

### Problem: Idempotency Not Working (Duplicate Captures)

**Symptoms:**
- Two captures within same hour
- Quota depleted faster than expected
- No "Idempotency hit" logs

**Diagnosis:**
```kusto
traces
| where timestamp > ago(1h)
| where message contains "odds-capture"
| where message contains "Idempotency miss" or message contains "Starting odds capture"
| project timestamp, run_id = extract(@"run_id=([^,]+)", 1, message)
```

**Resolution:**
1. Check idempotency blob storage:
   ```bash
   az storage blob list \
     --account-name azstw4mvyt43ca5us \
     --container-name gbsv-nfl-data \
     --prefix idempotency/odds-capture/ \
     --query "[].name" -o tsv
   ```
2. If no blobs: Managed identity lacks Blob Data Contributor role
3. If blobs exist but not read: Check Application Insights for `ResourceNotFoundError` or permission errors
4. Verify `IdempotencyTracker` initialization in function code

### Problem: Deployment Keeps Re-Deploying Same Commit

**Symptoms:**
- Every pipeline run deploys, even with same SHA
- `DEPLOYMENT_COMMIT_SHA` tag not set on Function App

**Diagnosis:**
```bash
az functionapp config appsettings list \
  -g nfl_gbsv_v1.26_az_rg \
  -n azfnw4mvyt43ca5us \
  --query "[?name=='DEPLOYMENT_COMMIT_SHA'].{name:name, value:value}"
```

**Resolution:**
1. If `DEPLOYMENT_COMMIT_SHA` missing: Pipeline script failed to set tag
2. Check deploy stage logs for `az functionapp config appsettings set` failures
3. Verify service connection has Contributor role on Function App
4. Manual tag current commit:
   ```bash
   CURRENT_SHA=$(git rev-parse HEAD)
   az functionapp config appsettings set \
     -g nfl_gbsv_v1.26_az_rg \
     -n azfnw4mvyt43ca5us \
     --settings DEPLOYMENT_COMMIT_SHA="$CURRENT_SHA"
   ```

### Problem: force=true Always Required

**Symptoms:**
- Operators must use `force=true` on every manual trigger
- Normal triggers return stale idempotency records

**Diagnosis:**
```kusto
traces
| where message contains "Idempotency hit"
| extend 
    run_id = extract(@"run_id=([^,]+)", 1, message),
    original_utc = extract(@"captured_at=([^,]+)", 1, message)
| project timestamp, run_id, original_utc, age_hours = datetime_diff('hour', timestamp, todatetime(original_utc))
| order by timestamp desc
```

**Resolution:**
1. If `age_hours` > 24: Idempotency window too wide; reduce to hourly
2. If `original_utc` is far in past: Old idempotency record not purged; delete manually:
   ```bash
   az storage blob delete-batch \
     --account-name azstw4mvyt43ca5us \
     --source gbsv-nfl-data \
     --pattern "idempotency/odds-capture/2026-10-10/*"  # Old date
   ```
3. Consider implementing TTL cleanup job for idempotency records > 7 days old

## Operational Procedures

### Force Fresh Capture (Explicit Override)

**When:** Stale odds detected, timer failed, or backfill required

**Procedure:**
```bash
# 1. Check current idempotency state
az storage blob list \
  --account-name azstw4mvyt43ca5us \
  --container-name gbsv-nfl-data \
  --prefix idempotency/odds-capture/$(date -u +%Y-%m-%d)/ \
  --query "[-1].{name:name, lastModified:properties.lastModified}" -o table

# 2. Trigger with force=true
curl -X POST \
  -H "x-functions-key: $FUNCTION_KEY" \
  "https://azfnw4mvyt43ca5us.azurewebsites.net/api/odds/capture?season=2026&force=true"

# 3. Verify new capture in Application Insights
az monitor app-insights query \
  --app azaiw4mvyt43ca5us \
  --analytics-query "traces | where message contains 'force=true' | where timestamp > ago(5m) | project timestamp, message"
```

**Documentation:** Record reason for override in incident log or change ticket.

### Break Stuck Lock (Emergency)

**When:** Lock held > 10 minutes, blocking all captures

**Procedure:**
```bash
# 1. Identify lock blob
HOUR=$(date -u +%Y-%m-%d-%H)
LOCK_BLOB="locks/odds-capture-2026-${HOUR}.lock"

# 2. Break lease
az storage blob lease break \
  --account-name azstw4mvyt43ca5us \
  --container-name gbsv-nfl-data \
  --blob-name "$LOCK_BLOB" \
  --break-period 0

# 3. Verify lease broken
az storage blob show \
  --account-name azstw4mvyt43ca5us \
  --container-name gbsv-nfl-data \
  --name "$LOCK_BLOB" \
  --query "properties.lease.state"
# Output: "broken" or "available"

# 4. Retry manual trigger
curl -X POST ... /api/odds/capture?season=2026
```

**Caution:** Breaking a lease mid-capture may cause incomplete data writes. Use only when capture is confirmed stale/stuck.

### Purge Old Idempotency Records

**When:** Idempotency blob container growing (> 10 GB), or old records interfering

**Procedure:**
```bash
# Delete idempotency records older than 7 days
CUTOFF_DATE=$(date -u -d '7 days ago' +%Y-%m-%d)

az storage blob delete-batch \
  --account-name azstw4mvyt43ca5us \
  --source gbsv-nfl-data \
  --pattern "idempotency/*/*" \
  --if-unmodified-since "$CUTOFF_DATE"
```

**Automation:** Consider Azure Function timer to purge weekly.

### Redeploy After Failed Deployment

**When:** Deployment stage failed, Function App in degraded state

**Procedure:**
```bash
# 1. Identify last known-good commit
git log --oneline -10

# 2. Manually run deploy pipeline on good commit
az pipelines run \
  --organization https://dev.azure.com/greenbiercapital \
  --project gbsv-dashboard \
  --name "nfl-gbsv-deploy" \
  --branch main \
  --commit <good-commit-sha>

# 3. Or use azd locally
azd env select nfl-gbsv-v126-dev
azd deploy api --no-prompt
```

## Escalation

**Tier 1 (Self-Service):**
- Manual trigger with force=true
- Break stuck lock (< 10 min stuck)
- Restart Function App

**Tier 2 (On-Call Engineer):**
- Investigate Application Insights for exception patterns
- Purge old idempotency records
- Redeploy from known-good commit

**Tier 3 (Platform Team):**
- Blob storage connectivity issues
- Managed identity RBAC misconfiguration
- Azure DevOps pipeline service connection failures
- Persistent lock acquisition failures across all scopes

## References

- [Concurrency Control Architecture](../architecture/CONCURRENCY_CONTROL.md)
- [Deployment Runbook](DEPLOYMENT.md)
- [Odds Capture Evidence](ODDS_CAPTURE_EVIDENCE.md)
