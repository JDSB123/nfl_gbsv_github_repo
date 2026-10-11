# Totals Over-Bias Root Cause Analysis

**Date:** 2026-10-11  
**Issue:** Model predicts totals ~0.7-1.4 points higher than closing lines on 2022-2025 test data

## Summary

The NFL totals regression model exhibits systematic over-bias, predicting 61.8-64.1% OVER when actual over rate is 49.1%. The bias worsened significantly in 2024 (+1.35 points, 73% predicted over vs 53% actual).

## Evidence

### By-Season Bias (2022+ Training)

| Season | Mean Pred | Mean Close | Mean Actual | Bias vs Market | Pred Over % | Actual Over % | Over Rate Bias |
|--------|-----------|------------|-------------|----------------|-------------|---------------|----------------|
| 2022   | 43.72     | 44.04      | 44.19       | -0.32          | 52.4%       | 45.2%         | +7.1%          |
| 2023   | 43.68     | 43.13      | 43.80       | +0.56          | 54.7%       | 45.6%         | +9.1%          |
| 2024   | 45.83     | 44.48      | 46.02       | +1.35          | 73.3%       | 53.3%         | +20.0%         |
| 2025   | 46.06     | 44.88      | 45.96       | +1.18          | 65.6%       | 51.9%         | +13.7%         |

### Historical Context

Average closing total by season:

```
2015-2019: 45.4 ± 0.9 points
2020-2021: 47.4 points (COVID-era high scoring)
2022-2025: 44.2 points (return to lower scoring)
```

## Root Cause

**Feature-driven systematic bias + insufficient market anchoring**: 

### Finding 1: Training window doesn't matter

Testing with `train_min_season` of 2015, 2018, and 2022 all produce the same +1.27 point bias on 2024-2025. This rules out "old high-scoring data contamination" as the root cause.

### Finding 2: Ridge regression is not perfectly market-anchored

The model includes `market_total` as a feature, but ridge regression learns:
```
predicted_total = intercept + coef_market * market_total + coef_injuries * injuries + coef_epa * epa + ...
```

For perfect market anchoring, we would need `coef_market ≈ 1.0` and `intercept ≈ 0` with all other feature coefficients summing to zero on average. But ridge regularization doesn't enforce this constraint.

### Finding 3: EPA and other features drive bias

Sample 2024_W1 game:
- Predicted: 49.50
- Market total: 46.00
- Actual: 47.00
- Residual: +3.50

The model's training mean was 43.92 (lower than the 46.00 market), yet it predicted 49.50. This suggests offensive/defensive EPA features or other contextual features are systematically inflating predictions beyond the market anchor.

### Why this happens

1. **EPA features may be stale**: Rolling EPA stats (offense/defense efficiency) computed through week N-1 may not reflect recent team changes, injuries, or scheme adjustments that the market has already priced in
2. **Feature multicollinearity**: EPA features correlate with market spread/total, so ridge may be double-counting offensive strength
3. **No explicit residual target**: The model predicts absolute total points, not residuals from the market line

## Proposed Fix

### Option 1: **Predict residuals from market_total (recommended)**

Instead of predicting absolute total points, predict:
```python
y_train = actual_total - market_total  # residual from market
```

Then at inference:
```python
predicted_total = market_total + model.predict(X)  # residual + market
```

This forces perfect market anchoring - if all features are uninformative, the model predicts zero residual and outputs the market line.

**Implementation:**
```python
# In walk_forward_regress_predict, for 'over' target:
if spec.kind == "total":
    # Compute residual target
    y_train = train_outcome - train_market_total
    model = fit_regressor(X_train, y_train, learner)
    
    # Predict residual
    residual = model.predict(X_test)
    
    # Add back market total
    mu = test_market_total + residual
```

## Proposed Fix

### Attempted Fixes (FAILED)

#### ❌ Option 1: Predict residuals from market_total

Trained on `y = actual_total - market_total` and added market line back at prediction.

**Result:** WORSE - bias increased from +1.27 to +1.37, over-rate bias from 17% to 40%. Removing `market_total` from features caused model to rely entirely on EPA/injuries which are even more miscalibrated.

#### ❌ Option 2: Remove EPA features

Excluded all `*epa*` and `*cpoe*` features from total predictions.

**Result:** NO IMPROVEMENT - bias still +1.27. EPA features are not the root cause.

### Recommended Fix: Post-Hoc Linear Calibration

The root cause is **out-of-sample distribution shift**: the relationship between features and scoring changed between training (2022-2023, mean residual +0.24) and test (2024-2025, mean residual +1.27).

The simplest fix that doesn't break the core model:

```python
# After walk-forward prediction, apply linear correction
# Tune alpha on validation folds to minimize bias while preserving MAE
predicted_total_calibrated = market_total + alpha * (predicted_total - market_total)
```

Where `alpha` is a shrinkage parameter (e.g. `alpha=0.5` would halve the deviation from market).

**Implementation:**
1. Add optional `calibrate_totals: bool = False` flag to `walk_forward_regress_predict`
2. When enabled for total targets, compute validation-fold optimal alpha
3. Apply correction to test predictions

**Advantages:**
- Minimal code change (post-processing only)
- Preserves existing feature engineering and model structure
- Can be A/B tested easily (flag-gated)
- Doesn't require retraining

## Test Plan

### Test 1: Predict residuals (Option 1)

Create a modified `walk_forward_regress_predict_residual` function that:
1. Trains on `y = actual_total - market_total`
2. Predicts residual at test time
3. Returns `mu = market_total + predicted_residual`

Expected result: Bias vs market near zero, over-rate predictions closer to 50%.

### Test 2: Measure feature contributions

For a single 2024 fold, inspect:
- Ridge coefficients on each feature
- Coefficient on `market_total` (should be close to 1.0 in absolute model, or removed in residual model)
- Contribution of EPA features to the +1.27 bias

### Test 3: Remove EPA features

Re-run evaluation with `market_total`, injuries, and travel features only (no EPA). Measure if bias is reduced.

### Test 4: Verify training window is not the cause (DONE)

✓ **Result**: Tested 2015+, 2018+, 2022+ — all produce +1.27 bias. Training window is not the root cause.

## Acceptance Criteria

Fix is successful if:
1. Mean predicted total - mean closing total < 0.5 points across 2024-2025
2. Predicted over rate within ±5% of actual over rate
3. Model still beats market baseline MAE (currently ~45% win rate for totals)

## Next Steps

1. Implement test script to run Option 1 (2018+ training)
2. Compare metrics to current 2022+ baseline
3. If successful, propose PR to set `DEFAULT_TRAIN_MIN_SEASON_TOTALS = 2018` or add per-target training windows
4. Add regression test to CI that fails if mean bias exceeds threshold
