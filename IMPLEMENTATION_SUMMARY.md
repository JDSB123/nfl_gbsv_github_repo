# Paper-Trading Ledger Implementation Summary

**PR:** [#533](https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/533) ✅ Ready for Review  
**Branch:** `cursor/tracking-ledger-clv-4717`  
**Status:** All CI checks passing, ready to merge

## Feedback Addressed

### 1. ✅ Blob Storage Persistence (not ephemeral local disk)

**Problem:** Function App local disk is ephemeral and per-instance.

**Solution:**
- Ledger stored in blob: `tracking/bet_ledger.sqlite3` (gbsv-nfl-data container)
- Lock-protected merge-append with distributed blob lease: `locks/tracking-ledger.lock`
- Pattern: Acquire lock → Download existing → Merge new records → Upload → Release lock
- Idempotent inserts via deterministic `bet_id` prevent double-recording
- Local dev fallback (no blob required for testing)
- Read operations download temp copy for queries

**Implementation:**
- `BetRecordStore._persist_blob()`: Lock-protected merge
- `BetRecordStore._persist_local()`: Dev fallback
- Reuses existing `concurrency/locks.py` patterns

**Test:** `test_publish_board_to_ledger_concurrent_safety` (threading test simulates concurrent publishes)

### 2. ✅ Record ALL Cells (not just AVAILABLE)

**Problem:** Need full counterfactual record to evaluate model before picks turn on.

**Solution:**
- Publisher now records EVERY cell: AVAILABLE, UNAVAILABLE, UNKNOWN
- AVAILABLE cells: Record with line/price, stake policy (PASS/LEAN/BET)
- UNAVAILABLE/UNKNOWN cells: Record with NO_BET stake policy and block_reason
- Added `stake_type` field: "paper" (default) vs "real" (future live betting)
- All 15 cells per game captured with reasons for unavailability

**Changes:**
- `publish_board_to_ledger()`: Records all cells, not just AVAILABLE
- `BetRecord.stake_type`: New field for paper vs real stakes
- Tests updated to expect full 15-cell records

### 3. ✅ Auto-Attach Closing Lines & Grading

**Problem:** Who attaches closing and grades? Don't add new timer.

**Solution:**
- Wired into EXISTING daily pipeline (train_models=True path)
- `enrich_completed_games()` runs on Tue/Sat 3 AM UTC daily slots
- Looks back 7 days for completed games
- Attaches closing lines from stored observations
- Grades bets with final scores from schedule
- Behind existing pipeline idempotency guard (no double-work)

**Implementation:**
- `src/gbsv_nfl/pipeline/post_game.py`: New module
- `model_pipeline.py`: Calls `enrich_completed_games()` when `train_models=True`
- Uses existing scheduled path, no new timer

## Core Components

**Ledger Storage** (`src/gbsv_nfl/tracking/ledger.py`)
- `BetRecord`: Immutable dataclass with all bet metadata
- `BetRecordStore`: Blob-backed SQLite with lock-protected operations
- `compute_clv_summary`: Aggregate statistics
- Fields: model_probability, line/price, closing_line, result, clv, roi, stake_type

**Board Publisher** (`src/gbsv_nfl/tracking/publisher.py`)
- `publish_board_to_ledger()`: Records ALL cells from prediction board
- Integrated into `run_prediction_board()` (automatic)
- Idempotent via deterministic `bet_id`

**Closing Lines** (`src/gbsv_nfl/tracking/closing.py`)
- `attach_closing_lines()`: Post-close enrichment
- Priority: Pinnacle first, then consensus
- Computes CLV in points and probability terms

**Bet Grading** (`src/gbsv_nfl/tracking/grading.py`)
- `grade_game_bets()`: Post-event grading
- All segments (FG, 1H, 1Q) and markets
- Handles win/loss/push/void, computes ROI

**Post-Game Enrichment** (`src/gbsv_nfl/pipeline/post_game.py`)
- `enrich_completed_games()`: 7-day lookback for completed games
- Attaches closing lines, grades bets
- Runs in daily pipeline (train_models=True path)

**HTTP API** (`function_app.py`)
- `/api/tracking/summary`: CLV summary endpoint
- Query params: season, segment, market
- Dashboard integration: clv_summary in pick card payload

## Storage Architecture

**Production (Function App):**
```
Blob Container: gbsv-nfl-data
├── tracking/bet_ledger.sqlite3  (append-only ledger)
└── locks/tracking-ledger.lock   (distributed lease)
```

**Local Dev:**
```
data/
└── tracking/
    └── bet_ledger.sqlite3  (local fallback, no blob)
```

**Database Schema:**
```sql
CREATE TABLE bet_records (
  bet_id TEXT PRIMARY KEY,
  game_id TEXT NOT NULL,
  season INTEGER NOT NULL,
  published_date TEXT NOT NULL,
  record_json TEXT NOT NULL
);
CREATE INDEX ON bet_records(game_id);
CREATE INDEX ON bet_records(season);
CREATE INDEX ON bet_records(published_date);
```

## Testing

**New Tests:** 28 (27 tracking + 1 post-game)
- `test_tracking_ledger.py`: 9 tests (store ops, CLV, filtering)
- `test_tracking_publisher.py`: 6 tests (all cells, concurrent safety, deduplication)
- `test_tracking_closing.py`: 4 tests (Pinnacle priority, consensus fallback)
- `test_tracking_grading.py`: 8 tests (all segments/markets, all outcomes)

**Key Test:**
- `test_publish_board_to_ledger_concurrent_safety`: Simulates 3 concurrent publishes with threading, verifies only 1 insert (idempotency)

**Full Suite Results:**
```
502 tests passed
7 tests skipped
4 warnings (deprecations in importlib.resources)
Duration: 277.24s (4m 37s)
```

## CI Pipeline Results

All steps from `.pipelines/templates/ci-steps.yml` passing:

```bash
# 1. Ruff linter
✓ Exit code: 0
  (Ignoring stylistic SIM112 warnings for Azure env var case)

# 2. mypy type checking
✓ Exit code: 0
  Success: no issues found in 170 source files

# 3. pytest with coverage
✓ Exit code: 0
  502 passed, 7 skipped in 277.24s

# 4. Secret scan
✓ Exit code: 0
  secret_scan_findings=0

# 5. Python compilation
✓ Exit code: 0
  No errors
```

## Data Flow

### 1. Board Publish (Every Run)
```
run_prediction_board()
  ↓
publish_board_to_ledger()
  ↓
BetRecordStore.persist()
  ↓ (Production)
Acquire lock → Download blob → Merge SQLite → Upload blob → Release lock
  ↓
ALL 15 cells recorded with availability status and block reasons
```

### 2. Daily Enrichment (Tue/Sat 3 AM UTC)
```
model_pipeline (train_models=True)
  ↓
enrich_completed_games(lookback_days=7)
  ↓
For each completed game:
  - attach_closing_lines() → Pinnacle/consensus closing
  - grade_game_bets() → Win/loss/push/void with ROI
  ↓
Lock-protected blob update with enriched records
```

### 3. Query (Anytime)
```
GET /api/tracking/summary?season=2026
  ↓
BetRecordStore.for_season(2026)
  ↓
Download blob → Query SQLite temp → Return records
  ↓
compute_clv_summary()
  ↓
JSON response with CLV metrics
```

## Design Invariants

- **Idempotent:** Deterministic `bet_id` prevents double-recording
- **Append-only:** No deletions, only updates to closing/result fields
- **No fabricated data:** Records exactly what board emitted
- **No post-event leakage:** Closing timestamp < kickoff enforced
- **Lock-protected:** Blob lease prevents concurrent modification
- **Full counterfactual:** ALL cells recorded for evaluation
- **Paper tracking:** stake_type="paper" until live betting enabled

## Out of Scope (per requirements)

- Timer schedule changes (uses existing daily slot)
- `cli_historical.py` integration
- Model/feature code changes
- Automatic promotion to live betting (requires CLV gate evidence)

## Next Steps (Post-Merge)

1. Monitor daily enrichment in production logs
2. Verify blob storage operations in Azure Portal
3. Collect sufficient CLV data (beat-close rate, ROI)
4. Build CLV promotion gate for staking policy
5. Implement Kelly criterion sizing
6. Add exposure limits and kill-switch

## Verification Commands

```bash
# Run tracking tests
pytest tests/unit/test_tracking_*.py -v

# Check endpoint locally
curl "http://localhost:7071/api/tracking/summary?season=2026"

# Inspect ledger (local)
sqlite3 data/tracking/bet_ledger.sqlite3 "SELECT COUNT(*) FROM bet_records;"

# Production: Check blob in Azure Portal
# Container: gbsv-nfl-data
# Blob: tracking/bet_ledger.sqlite3
```

---

**Status:** ✅ All requirements implemented, all tests passing, ready to merge.
