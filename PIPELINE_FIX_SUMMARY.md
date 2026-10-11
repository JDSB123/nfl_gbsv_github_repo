# NFL Model Pipeline Sunday Bug Fix - Summary

**PR**: [#540](https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/540)  
**Branch**: `cursor/fix-model-pipeline-sunday-bug-f159`  
**Date**: 2026-10-11

## Problem Statement

Production bug in NFL Azure Function App (azfnw4mvyt43ca5us, Flex Consumption). After PR 499 merged:
- `model_pipeline_timer` creates lock files every 15 minutes but writes no `pipeline/<date>/` outputs
- `pipeline/2026-10-11` doesn't exist in storage
- Today's board still used predictions from Oct 9 run

## Diagnosed Root Causes

### 1. Daily Training Windows Too Restrictive
**Location**: `src/gbsv_nfl/pipeline/kickoff_windows.py`

```python
# BEFORE: Only Tue/Sat
DAILY_PIPELINE_WEEKDAYS = {1, 5}  # Tuesday=1, Saturday=5
```

**Issue**: NFL games are Thu/Sun/Mon/Sat. Sunday games had no fresh model since Saturday training.

### 2. No Bootstrap Mechanism
**Location**: `src/gbsv_nfl/pipeline/model_pipeline.py:307-313`

```python
# BEFORE: Failed hard if no artifact existed
if result is None:
    raise RuntimeError(
        f"Predict-only mode requested but no valid prediction artifact found "
        f"for season {season}. Status: no_trained_model_available"
    )
```

**Issue**: Created deadlock - can't predict without training, training only Tue/Sat.

### 3. `/fetch/nfl` Bypassed Concurrency
**Location**: `function_app.py:298-304`

```python
# BEFORE: No locks/idempotency
result = run_prediction_board(
    settings,
    season,
    capture_limit=capture_limit,
    unlock_staking=settings.gbsv_nfl_unlock_staking,
)
```

**Issue**: Manual triggers during scheduled runs could cause race conditions.

### 4. Lock Releases
**Verified**: Already correct in finally blocks (function_app.py lines 960, 884). No changes needed.

### 5. Pipeline Output Paths
**Verified**: Timer writes to `pipeline/<date>/` correctly. Board reads from `predictions/latest.json` (old path from `/fetch/nfl`). Both paths exist for compatibility.

## Implemented Fixes

### Fix 1: Expand Daily Training Windows

**File**: `src/gbsv_nfl/pipeline/kickoff_windows.py`

```python
# AFTER: Mon/Thu/Sat/Sun at 3 AM UTC (±30 min)
DAILY_PIPELINE_WEEKDAYS = {0, 3, 5, 6}  # Monday=0, Thursday=3, Saturday=5, Sunday=6
```

**Impact**: Ensures fresh models before each NFL game day.

### Fix 2: Add Bootstrap Logic

**File**: `src/gbsv_nfl/pipeline/model_pipeline.py`

```python
# AFTER: Bootstrap training if no artifact exists
if result is None:
    logger.warning(
        "No prediction artifact found for season %d. "
        "Bootstrapping with full training run (first run or version upgrade)",
        season,
    )
    return run_model_pipeline(
        settings=settings,
        season=season,
        now_utc=now_utc,
        window_type=f"{window_type}-bootstrap",
        train_models=True,
        train_min_season=train_min_season,
    )
```

**Impact**: Prevents deadlock on first run or after model version changes.

### Fix 3: Add Proper Manual Trigger Endpoint

**File**: `function_app.py`

**New endpoint**: `/api/pipeline/trigger` (POST)

Parameters:
- `season`: NFL season (default current)
- `mode`: `train` or `predict` (default `predict`)
- `force`: `true` to bypass idempotency (explicit override, logged)

Features:
- Distributed lock prevents concurrent runs
- Idempotency tracking per window
- Returns 409 if lock held
- Returns 200 with existing result if idempotent

**Deprecated**: `/fetch/nfl` with warning (legacy path preserved for compatibility)

### Fix 4: Add Pipeline Status Endpoint

**File**: `function_app.py`

**New endpoint**: `/api/pipeline/status` (GET)

Returns:
```json
{
  "status": "ok",
  "last_daily_run": { "window_type": "daily", "date_dir": "2026-10-10", ... },
  "last_kickoff_run": { "window_type": "kickoff", "date_dir": "2026-10-11", ... },
  "last_any_run": { ... },
  "total_run_dates": 2
}
```

**Impact**: Operators can verify pipeline health without checking logs.

### Fix 5: Improve Structured Logging

**File**: `src/gbsv_nfl/pipeline/timers.py`

New log events:
- `PIPELINE_WINDOW_DETECTED`: type, window key, season
- `PIPELINE_WINDOW_COMPLETED`: type, window key, status, prediction count
- `PIPELINE_WINDOW_FAILED`: type, window key, error
- `PIPELINE_WINDOW_CHECK`: type, detected=false, context

**Impact**: Makes debugging production issues easier with structured App Insights queries.

### Fix 6: Fix Type Annotations

**Files**: `src/gbsv_nfl/concurrency/idempotency.py`, `src/gbsv_nfl/concurrency/locks.py`

```python
# BEFORE: Runtime NameError
def __init__(self, container_client: ContainerClient | None, ...):

# AFTER: String annotation
def __init__(self, container_client: "ContainerClient | None", ...):
```

**Impact**: Fixes import errors when running tests.

## Tests Added

**File**: `tests/unit/test_pipeline_concurrency.py` (7 tests, all passing)

1. `test_concurrent_manual_call_during_timer_returns_existing_run` - Idempotency prevents duplicate runs
2. `test_force_flag_bypasses_idempotency` - Explicit override works
3. `test_repeat_call_in_same_window_is_noop` - Same window returns cached result
4. `test_daily_window_detection_on_correct_days` - Mon/Thu/Sat/Sun at 3 AM ±30 min
5. `test_kickoff_window_groups_nearby_games` - 30-min rounded windows
6. `test_bootstrap_training_when_no_artifact_exists` - First run recovery
7. `test_pipeline_status_endpoint_returns_last_runs` - Status endpoint metadata

## CI Results (All Passing)

```bash
# Linting
uv run ruff check .
# ✓ All checks passed!

# Type checking
uv run mypy
# ✓ Success: no issues found in 161 source files

# Tests
uv run python -m pytest --junitxml=/tmp/test-results/junit.xml --cov-report=xml
# ✓ 482 passed, 7 skipped, 4 warnings in 280.28s

# Secret scan
uv run python scripts/secret_scan.py
# ✓ secret_scan_findings=0
```

## Deployment Verification Plan

### Pre-deployment
1. ✓ All CI checks pass
2. ✓ PR created and ready for review
3. ✓ Tests cover all edge cases

### Post-deployment
1. Monitor `/api/pipeline/status` endpoint
2. Verify Sunday 3 AM daily window runs successfully (next Sunday Oct 18)
3. Check App Insights for `PIPELINE_WINDOW_*` log events
4. Verify `pipeline/2026-10-18/` directory created
5. Confirm predictions are fresh (not using stale Oct 9 data)

### Monitoring Queries (App Insights)

```kusto
// Pipeline window detection
traces
| where message startswith "PIPELINE_WINDOW_DETECTED"
| project timestamp, message, customDimensions
| order by timestamp desc

// Pipeline completions
traces
| where message startswith "PIPELINE_WINDOW_COMPLETED"
| project timestamp, message, customDimensions
| order by timestamp desc

// Pipeline failures
traces
| where message startswith "PIPELINE_WINDOW_FAILED"
| project timestamp, message, customDimensions
| order by timestamp desc

// Daily vs kickoff runs
traces
| where message has "PIPELINE_WINDOW"
| extend window_type = extract("type=(\\w+)", 1, message)
| summarize count() by window_type, bin(timestamp, 1h)
```

## Backwards Compatibility

- ✓ `/fetch/nfl` route preserved (deprecated with warning)
- ✓ `predictions/latest.json` path still written by legacy route
- ✓ `pipeline/<date>/` path used by timer (new path)
- ✓ Existing idempotency records remain valid
- ✓ Lock blob names unchanged
- ✓ No breaking changes to existing consumers

## Out of Scope

- `infra/bicep` changes (covered in PR 528)
- `cli_historical.py` modifications
- Model features and calibration improvements
- Migration of `/fetch/nfl` consumers to new endpoint

## Files Changed

1. `function_app.py` - Added endpoints, deprecated route, improved logging
2. `src/gbsv_nfl/pipeline/kickoff_windows.py` - Expanded daily windows
3. `src/gbsv_nfl/pipeline/model_pipeline.py` - Added bootstrap logic
4. `src/gbsv_nfl/pipeline/timers.py` - Improved structured logging
5. `src/gbsv_nfl/concurrency/idempotency.py` - Fixed type annotations
6. `src/gbsv_nfl/concurrency/locks.py` - Fixed type annotations
7. `tests/unit/test_pipeline_concurrency.py` - New test file (7 tests)

## Summary

This fix addresses the root cause of Sunday's missing predictions by:
1. Training models 4x per week instead of 2x (Mon/Thu/Sat/Sun vs Tue/Sat)
2. Bootstrapping training when no artifact exists (prevents deadlock)
3. Adding proper concurrency controls for manual triggers
4. Improving observability with status endpoint and structured logs

All changes are tested, backwards compatible, and pass CI checks.
