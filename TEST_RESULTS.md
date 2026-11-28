# Test Results - ML Quote Pairing Fix

## Executive Summary
**Status**: All tests passing, ready for deployment
- ✅ 1324/1324 tests pass
- ✅ Ruff lint clean
- ✅ Mypy type check clean
- ✅ Regression test added and passing

## Root Cause Confirmed
The production issue (noncomplementary ML probabilities like BUF@NYJ .200+.772) was caused by mixing quotes from different sources in `attach_dashboard_preview`:

1. `board_preview.py` sets `market_home_ml_prob` from FG ML cell's consensus quote
2. `board_preview_segments.py` used `setdefault` to fill `market_away_ml_prob` from FG segment's moneyline
3. These could be from different snapshots or bookmakers, breaking complementarity

## Fix Applied
Modified `src/gbsv_nfl/pipeline/board_preview_segments.py::attach_dashboard_preview`:

**When preview has FG ML cell** (market_home_ml_prob is set):
- Compute `market_away_ml_prob = 1.0 - market_home_ml_prob` (guaranteed complementary)
- Do NOT overwrite `market_away_ml` price (already set from same quote pair in preview)

**When preview lacks FG ML cell**:
- Safely use segment's FG moneyline values (already internally complementary)

**Also reverted**: Unrelated `market_quotes.py` median-book-pair change (separate medians of complementary pairs already sum to 1.0, not root cause)

## Test Execution Results

### Focused Regression Test
```bash
$ uv run pytest tests/unit/test_picks.py::test_board_ml_probabilities_must_be_complementary_end_to_end -xvs
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-8.4.2, pluggy-1.6.0
collected 1 item

tests/unit/test_picks.py::test_board_ml_probabilities_must_be_complementary_end_to_end PASSED

============================== 1 passed in 0.93s ===============================
```

### Full Test Suite
```bash
$ uv run pytest tests/ --tb=short
============ 1324 passed, 1 skipped, 4 warnings in 89.00s (0:01:28) ============
```

### Linting
```bash
$ uv run ruff check .
All checks passed!
```

### Type Checking
```bash
$ uv run mypy
Success: no issues found in 314 source files
```

## Changes Summary
### Modified Files
1. `src/gbsv_nfl/pipeline/board_preview_segments.py` - Fix quote mixing
2. `src/gbsv_nfl/evaluation/market_quotes.py` - Revert unrelated change
3. `tests/unit/test_picks.py` - Add regression test

### Commits
- Commit 6397167: "Fix ML quote pairing: prevent mixed prices/probs from different snapshots"

### PR Status
- PR #1238: https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/1238
- Branch: `cursor/fix-market-prob-qb-validation-85e9`
- Pushed to remote: ✅
- CI status: Pending (awaiting Azure DevOps pipeline)

## Outstanding Items (Not Blocking This Fix)

### Model Revalidation
**Status**: Data-blocked, cannot be completed without production data access
- Nov 8 `model_quality.json` shows unknown/ratings with no metrics
- Last real metrics (Nov 1): home_win logloss 0.6140 vs market 0.6129 on 3094 games
- Requires paid data captures for offline revalidation
- Quality diagnostics added in previous commits but full revalidation requires production access

### QB Freshness/Verification
**Status**: Requires authoritative data source access
- CLE@NO: Watson vs Sanders starter claim needs verification
- ARI@SEA: Lock/Minshew vs Darnold injury cache issue
- No hardcoded fixes applied (user requirement: no fabricated data)
- Proper resolution requires fresh authoritative depth chart and injury data access

These issues are scoped separately from the ML probability correctness fix per user instructions.
