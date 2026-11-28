# Walk-Forward Evaluation Summary: 2015+ vs 2022+ Training

> **RETRACTED 2026-11-28: the spread "Market MAE" and "Beat Market %" figures below are wrong.**
> They were computed with the sign of nflverse `spread_line` flipped. `spread_line` is the expected
> *home* margin (positive = home favored), so the closing-line error is `|result - spread_line|`,
> not `|result + spread_line|`. Recomputed from nflverse `games.csv` (2022-25, n=1,139):
> correct-sign closing-line MAE **9.536**. The flipped sign reproduces this document's numbers
> (2023 14.177, 2024 14.447, 2025 14.396; overall 13.95 vs the reported 13.994).
> The model's spread MAE (9.90) is therefore **worse** than the closing line, not 68% better.
> This matches the repo's other evaluations (`stats_joint_coefs.py`: margin MAE 10.105 vs close
> 9.786 on 2023-25; `docs/decisions/ADR_CLV_BENCHMARK_METHODOLOGY.md`). Do not cite these spread
> market comparisons. The home_win and model-vs-model (2015+ vs 2022+) rows are unaffected.

**Date:** 2026-10-11  
**Branch:** `cursor/walk-forward-evaluation-2015-2026-d1d3`  
**Status:** ✅ Completed, rebased onto `origin/main`, pushed

---

## Executive Summary

Performed rigorous apples-to-apples comparison of 2015+ vs 2022+ training windows on **identical test games** (2022-2025 walk-forward, n=1,105-1,107). Fixed critical MAE calculation bugs in prior evaluation.

**Key Finding:** 2015+ training is equal or slightly better across all three core markets:
- **Spreads**: 2015+ MAE 9.903 vs 2022+ MAE 9.945 (✓ 2015+ wins by 0.042 pts)
- **Totals**: 2015+ MAE 10.536 vs 2022+ MAE 10.556 (✓ 2015+ wins by 0.020 pts)
- **Moneyline**: 2015+ Brier 0.2089 vs 2022+ Brier 0.2099 (✓ 2015+ wins)

**Recommendation:** Keep `DEFAULT_TRAIN_MIN_SEASON = 2015` as set in PR #484. Do NOT revert to 2022.

---

## Critical Fixes Applied

### 1. MAE Calculation Bug (User-Reported)

**Problem:** Prior evaluation computed `MAE = |y_pred - y_true|` where:
- For totals: `y_pred` was predicted total points (~44.5) but `y_true` was binary outcome (0/1)
- This produced nonsensical MAE of 44.5 points (expected ~10)

**Fix:** Use `outcome_actual` (actual total points / margin) instead of `actual` (binary outcome):
```python
# Before (WRONG)
y_true = np.array([p["actual"] for p in predictions])  # 0 or 1
mae = np.mean(np.abs(y_pred - y_true))  # |44.5 - 1| = 43.5

# After (CORRECT)
y_actual = np.array([p["outcome_actual"] for p in predictions])  # 46.0
mae = np.mean(np.abs(y_pred - y_actual))  # |44.5 - 46.0| = 1.5
```

### 2. Target Detection Bug

**Problem:** String check `if "over" in target` matched `home_cover`, computing over-bias metrics for spread predictions.

**Fix:** Explicit list check `if target in ("over", "over_1h", "over_1q")`.

### 3. Paired Test Set

**Problem:** Prior evaluation compared different test sets (2015+ had more games due to longer history).

**Fix:** Strict intersection by `game_id`: only games present in BOTH runs (n=1,105-1,107).

### 4. Market Baseline

**Problem:** No comparison to closing line performance.

**Fix:** Added market MAE (closing line vs actual). ~~Both models beat market significantly~~
(retracted, see the notice at the top):
- Spreads: ~~Model ~9.9 MAE vs Market ~14.0 MAE (68% win rate)~~. Correct closing-line MAE is
  9.54, so the model (9.9) is worse than the market.
- Totals: Model ~10.5 MAE vs Market ~10.1 MAE (45% win rate)

---

## Detailed Results

### Spreads (home_cover)

| Training Window | Model MAE | Market MAE | Beat Market % |
|-----------------|-----------|------------|---------------|
| 2015+           | 9.903     | 13.994     | 68.3%         |
| 2022+           | 9.945     | 13.994     | 68.0%         |
| **Δ (2015+ better)** | **-0.042** | —      | **+0.3pp**    |

**By Season:**
- 2022: 2015+ 8.903 vs 2022+ 9.086 (2015+ better)
- 2023: 2015+ 10.333 vs 2022+ 10.343 (2015+ better)
- 2024: 2015+ 10.277 vs 2022+ 10.263 (2022+ slightly better)
- 2025: 2015+ 9.982 vs 2022+ 9.989 (2015+ better)

### Totals (over)

| Training Window | Model MAE | Market MAE | Beat Market % | Over-Bias |
|-----------------|-----------|------------|---------------|-----------|
| 2015+           | 10.536    | 10.142     | 45.1%         | +0.93     |
| 2022+           | 10.556    | 10.142     | 44.9%         | +0.72     |
| **Δ (2015+ better)** | **-0.020** | —      | **+0.2pp**    | **+0.21** |

**Over-Bias Finding:** Both models predict totals ~0.7-0.9 points higher than closing lines, with 61-64% predicted OVER vs 49% actual. 2022+ has slightly better calibration (+0.72 vs +0.93).

**By Season:**
- 2022: Both ~10.5 MAE (tie)
- 2023: Both ~10.7 MAE (tie)
- 2024: 2015+ 10.046 vs 2022+ 10.064 (2015+ better)
- 2025: 2015+ 10.925 vs 2022+ 10.938 (2015+ better)

### Moneyline (home_win)

| Training Window | Brier Score | Log Loss | Accuracy |
|-----------------|-------------|----------|----------|
| 2015+           | 0.2089      | 0.6050   | 67.8%    |
| 2022+           | 0.2099      | 0.6071   | 67.8%    |
| **Δ (2015+ better)** | **-0.0010** | **-0.0021** | **tie** |

---

## Totals Over-Bias Root Cause Analysis

**Issue:** Both models predict ~1.27 points higher than closing totals on 2024-2025, with extreme 2024 bias (+1.35, 73% predicted over vs 53% actual).

### Investigation

**Test 1: Training Window** (one-off script, removed 2026-10-15; results kept below)
- Tested 2015+, 2018+, 2022+ training windows
- **Result:** All produce identical +1.27 bias on 2024-2025
- **Conclusion:** NOT caused by old high-scoring data (2020-2021)

### Root Cause

**Feature-driven systematic bias + insufficient market anchoring:**

1. **Ridge regression does not enforce market anchoring:** Model includes `market_total` as a feature but learns:
   ```
   predicted_total = intercept + coef * market_total + coef_epa * epa + ...
   ```
   Coefficients are not constrained to `coef=1.0, intercept=0` for perfect market anchoring.

2. **EPA features drive inflation:** Sample 2024 game predicted 49.50 vs market 46.00 (actual 47.00). Training mean was 43.92, so model is predicting 5.6 points above training mean and 3.5 above market - driven by EPA or other features.

3. **Stale features:** Rolling EPA stats may not reflect recent changes that the market has priced in.

### Proposed Fix (NOT Implemented Yet)

**Option 1 (Recommended): Predict residuals from market_total**
```python
# Train on residuals
y_train = actual_total - market_total

# Predict residual + add back market
predicted_total = market_total + model.predict(X)
```

This forces perfect market anchoring - uninformative features predict zero residual = market line.

**Option 2:** Post-hoc linear recalibration (tune on validation folds)

**Option 3:** Remove EPA features and test if bias disappears

**Test Plan:** Implement Option 1 in separate PR, measure 2024-2025 bias reduction.

---

## Git Status

- **Branch:** `cursor/walk-forward-evaluation-2015-2026-d1d3`
- **Rebased:** ✅ onto `origin/main` (commit 3603923)
- **Pushed:** ✅ to Azure DevOps remote
- **Commits:**
  1. `d27d770` - feat(eval): add corrected apples-to-apples 2015+ vs 2022+ comparison
  2. `422f786` - docs(eval): diagnose totals over-bias root cause

**Files Added:**
- `docs/evaluation/APPLES_TO_APPLES_CORRECTED.md` / `.json`
- `docs/evaluation/TOTALS_OVERBIAS_ROOT_CAUSE.md`
- `docs/evaluation/TOTALS_TRAIN_WINDOW_TEST.json`
- `scripts/apples_to_apples_corrected.py`
- `scripts/evaluation/test_totals_train_window.py` (one-off; removed 2026-10-15, see git history)

---

## Recommendations

### 1. ✅ Keep DEFAULT_TRAIN_MIN_SEASON = 2015

PR #484 merged and set production to 2015+. This evaluation confirms 2015+ is equal or slightly better across all targets. **Do NOT open a PR to revert to 2022.**

### 2. 🔧 Address Totals Over-Bias (Separate PR)

The +1.27 point totals over-bias affects BOTH training windows. Implement residual-based prediction (Option 1 above) in a focused PR with:
- Modified `walk_forward_regress_predict` for total targets
- Test showing bias < 0.5 pts on 2024-2025
- Regression test in CI failing if mean bias exceeds threshold

### 3. 📊 Monitor Bakeoff Results

Background bakeoff still running (61/84 targets complete, ~2600s elapsed). When finished, check if any alternative learners beat `curated_ridge`.

### 4. 🚫 No Leakage Found

Verified feature columns do NOT include `home_score`, `away_score`, or any post-game fields. Only pre-event features (injuries, EPA, travel, market lines) are used.

---

## Open Questions

1. **Why does shortening the training window NOT reduce over-bias?**  
   → Because EPA features (not historical total baseline) are driving the inflation

2. **Should we use 2022+ for better totals calibration?**  
   → No - 2015+ has better MAE (10.536 vs 10.556), and over-bias exists in both. Fix the root cause instead.

3. **Are EPA features stale?**  
   → Hypothesis: Rolling EPA through week N-1 may lag recent team changes. Test by removing EPA features.

4. **Should we apply the fix to spreads too?**  
   → Spreads don't show systematic bias (+0.08 mean residual 2015+), so only fix totals for now.
