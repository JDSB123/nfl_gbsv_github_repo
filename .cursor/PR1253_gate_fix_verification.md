# PR #1253 Gate Regression Fix Verification

## Problem (commit 5c4af76)

Helper `_build_picks_snapshot_with_ledger_records` **bypassed** `_picks_response_uncached`:

```python
# BROKEN: Direct card publishing
result = build_today_pick_card(...)
doc = {**result.payload, "snapshot_generated_at_utc": ...}
container.upload_blob(..., json.dumps(doc))
```

### Lost Gates

1. **Hydration failure abort** (line 1017-1028)
2. **`evaluate_readiness` fail-closed** (line 1030-1040)  
3. **Degraded dashboard contract** (line 1094-1104):
   - `ready: True`, `ready_semantics: "card_published"`
   - `staking_ready: False`, `serving_status: "DEGRADED_RESEARCH_ONLY"`
   - `staking_blockers`, `warnings`, `official_bet_count: 0`, `official_bets: []`

## Solution (commit 672ad42)

**Route through existing wrapper**, inject only ledger records:

```python
# CORRECT: Preserves ALL gates
_timer_ledger_records = ledger_records
request = func.HttpRequest(method="GET", url="/api/nfl/fetch", ...)
response = _picks_response_uncached(request, dashboard_safe=True)
# Hydration check ✓
# Readiness check ✓
# Dashboard contract ✓
```

### Injection Points

1. Line 1065: Degraded path `build_today_pick_card(..., ledger_records=_timer_ledger_records)`
2. Line 1124: Normal path `build_today_pick_card(..., ledger_records=_timer_ledger_records)`

### Flow

```
Timer
  ↓
BetRecordStore.for_season() → tuple[BetRecord, ...] (once)
  ↓
Stash in _timer_ledger_records (thread-local)
  ↓
3 horizons × _build_picks_snapshot_with_ledger_records()
  ↓
Create HttpRequest → _picks_response_uncached(dashboard_safe=True)
  ↓
Hydration check (abort if failed) ✓
  ↓
evaluate_readiness (fail-closed) ✓
  ↓
Degraded? → full dashboard contract ✓
  ↓
build_today_pick_card(ledger_records=_timer_ledger_records)
  ↓
JSON encode + upload snapshot
```

## Test Coverage

1. `test_snapshot_timer_orchestration_one_store_sync_three_cards`  
   - 1 store sync, 3 successful cards with CLV summary
2. `test_snapshot_timer_failed_store_sync_fallback`  
   - Timer sync fails → 3 individual syncs (4 total)
3. `test_none_ledger_records_uses_betrecordstore_blob_sync`  
   - Normal callers unchanged
4. `test_ledger_records_passed_bypasses_store_sync`  
   - Optimization active when records passed
5. `test_grading_clv_readiness_semantics_unchanged`  
   - Identical record semantics

## Verification

```bash
pytest tests/ -x         # 1347 passed
ruff check               # All checks passed
mypy --strict            # Success
```

## Latency Improvement

**4 → 2 ledger downloads** (not 4 → 1):
- Generic `profile="picks"` hydration downloads ledger before authoritative sync
- Authoritative sync reuses records across 3 horizons

## Safety Guarantees

✅ Failed hydration → abort (status 500/503)  
✅ Failed readiness → fail closed (status 503)  
✅ Degraded readiness → full published dashboard contract (status 200)  
✅ Normal callers (`ledger_records=None`) unchanged  
✅ No gate reimplementation  
✅ No direct card publishing  
✅ Additive commits only
