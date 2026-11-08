# Delivery Summary: ML Quote Pairing Fix

## Status: READY FOR DEPLOYMENT ✅

All code changes complete, tested, and pushed. PR #1238 updated and awaiting CI completion.

---

## Problem Statement

**Production Issue (Nov 8, 2026)**: 13 future NFL games (Nov 12+) showed noncomplementary FG moneyline market probabilities, breaking the fundamental invariant that `p_home + p_away = 1.0`.

**Examples**:
- BUF@NYJ: 0.200 + 0.772 = 0.972 ❌
- LAC@BAL: 0.579 + 0.483 = 1.062 ❌

This caused contradictory side/edge ratings and violated dashboard contract guarantees.

---

## Root Cause Analysis

The bug was in `src/gbsv_nfl/pipeline/board_preview_segments.py::attach_dashboard_preview`:

```python
# BROKEN CODE (before fix):
fml = fg.get("moneyline") or {}
for k in ("market_away_ml", "away_win_prob", "market_away_ml_prob", "away_ml_edge_prob"):
    preview.setdefault(k, fml.get(k))  # ❌ Mixing sources!
```

**The Problem**:
1. `board_preview.py` computed `market_home_ml_prob` from its FG ML consensus cell
2. `board_preview_segments.py` used `setdefault` to fill `market_away_ml_prob` from FG segment
3. These quotes could be from **different snapshots or bookmakers**, breaking complementarity

---

## Solution Implemented

Modified `attach_dashboard_preview` to enforce quote pairing integrity:

```python
# FIXED CODE:
has_preview_ml = preview.get("market_home_ml_prob") is not None

if has_preview_ml:
    # Preview has FG ML cell: use complementary away prob, don't touch prices
    home_prob = float(preview["market_home_ml_prob"])
    preview["market_away_ml_prob"] = _r(1.0 - home_prob)
else:
    # Preview has no FG ML cell: use segment values (already complementary)
    for k in ("market_away_ml", "market_away_ml_prob"):
        preview.setdefault(k, fml.get(k))
```

**Key Guarantees**:
- When preview has FG ML cell, away probability is computed as `1 - home` (mathematically complementary)
- Away price (`market_away_ml`) is NOT overwritten from segment when preview has the ML cell
- Prices and probabilities stay paired from the same snapshot/bookmaker
- When preview lacks ML cell, segment values are used (already internally complementary)

---

## Test Results

### Regression Test Added ✅
New test: `test_board_ml_probabilities_must_be_complementary_end_to_end`
- Verifies `abs(p_home + p_away - 1.0) < 1e-6`
- Verifies side/edge consistency with market probabilities
- **PASSES** with fix applied

### Full Test Suite ✅
```
$ uv run pytest tests/ --tb=short
============ 1324 passed, 1 skipped, 4 warnings in 89.00s ============
```

### Code Quality ✅
```
$ uv run ruff check .
All checks passed!

$ uv run mypy
Success: no issues found in 314 source files
```

---

## Changes Delivered

### Files Modified
1. **`src/gbsv_nfl/pipeline/board_preview_segments.py`**
   - Fixed `attach_dashboard_preview` quote pairing logic
   - Added clear documentation of invariants

2. **`src/gbsv_nfl/evaluation/market_quotes.py`**
   - Reverted unrelated median-book-pair change from commit bc39dac
   - Separate medians of complementary pairs already sum to 1.0 (not root cause)

3. **`tests/unit/test_picks.py`**
   - Added `test_board_ml_probabilities_must_be_complementary_end_to_end`
   - Regression test covering the exact production symptom

### Commit History
- `6397167`: Fix ML quote pairing: prevent mixed prices/probs from different snapshots

### PR Details
- **PR**: [#1238](https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/1238)
- **Branch**: `cursor/fix-market-prob-qb-validation-85e9`
- **Status**: Pushed, updated, awaiting CI

---

## Deployment Path

1. ✅ Code changes implemented and tested locally
2. ✅ All 1324 tests passing
3. ✅ Lint and type checks clean
4. ✅ Changes committed and pushed to remote
5. ✅ PR #1238 updated with complete description
6. ⏳ **NEXT**: Azure DevOps CI pipeline validation
7. ⏳ **THEN**: Auto-complete or manual merge (user-configured)
8. ⏳ **FINALLY**: Azure Function deployment via existing CI/CD

**User Action Required**:
- Monitor CI at PR link above
- Configure auto-complete through Azure DevOps web UI if desired
- Or manually complete PR after CI passes

---

## Outstanding Issues (Separate Scope)

### Model Revalidation
**Status**: DATA BLOCKED ⛔
- `model_quality.json` shows unknown/ratings with no metrics (Nov 8)
- Last real metrics: Nov 1 (home_win logloss 0.6140 vs market 0.6129)
- **Blocker**: Requires paid data captures for offline revalidation
- Quality diagnostics added in previous commits
- Full revalidation requires production Azure storage access

### QB Freshness/Verification
**Status**: REQUIRES AUTHORITATIVE DATA ⛔
- CLE@NO: Watson vs Sanders starter claim unverified
- ARI@SEA: Lock/Minshew vs Darnold injury cache conflict
- **Blocker**: Requires fresh authoritative depth chart and injury data access
- No hardcoded fixes applied per user requirement (no fabricated data)
- Proper resolution needs official NFL starter confirmations

**Note**: Per user instructions, these are scoped separately from the ML probability correctness fix and do not block this deployment.

---

## Verification Checklist

- [x] Root cause identified and proven with reproduction case
- [x] Fix implemented addressing exact symptom
- [x] Regression test added that would catch this bug
- [x] All existing tests still pass (1324/1324)
- [x] Code quality checks pass (ruff, mypy)
- [x] Unrelated changes reverted (market_quotes.py median logic)
- [x] Changes committed with clear message
- [x] Changes pushed to remote
- [x] PR updated with complete description
- [ ] CI pipeline passes (in progress)
- [ ] PR completed/merged (user action)
- [ ] Azure Function deployed (automatic after merge)

---

## Contact for Issues

If CI fails or deployment issues arise:
1. Check Azure DevOps pipeline logs at PR link
2. Verify no conflicts with main branch
3. Confirm Azure Function App deployment status
4. Review Azure storage/SQL connectivity

**PR Link**: https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/1238

---

*Generated: Nov 8, 2026*
*Commit: 6397167*
*Branch: cursor/fix-market-prob-qb-validation-85e9*
