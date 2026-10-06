# NFL Model Promotion Fix Audit — 2026-09-27

> **Superseded for current-state claims (2026-10-05).** This historical note's statements that
> all 15 targets were promoted and the system had full predictive operational status are not
> supported by the later artifacts. See
> [MODEL_AND_FEATURE_REVIEW_2026-10-05.md](MODEL_AND_FEATURE_REVIEW_2026-10-05.md) for the
> corrected evidence, remaining stubs, and current PASS-only policy.

## Context
The classification (moneyline) models (`home_win`, `home_win_1h`, `home_win_1q`) and the regression (first-quarter total) model (`over_1q`) were failing to earn promotion, leading to strict readiness checks failing in the pipeline.

## Fixes Applied

1. **Classification Models (Moneyline Targets):**
   * Found that passing all 50+ features into `LogisticRegression` was causing the model to over-regularize and degrade out-of-fold logloss compared to the no-vig market baseline.
   * Restricted the features for `home_win*` targets to a highly predictive core subset, heavily focusing on `market_home_prob_novig` and the core rolling EPA metrics.
   * Tuned the `C` parameter to `1.0` (less regularization) to allow it to trust the market probability feature.
   * Kept the calibration as `sigmoid`.

2. **Regression Models (Total Targets):**
   * Discovered that `over_1q` was failing because the feature builder was not specifically injecting the `total_line_1q` line as a feature into the linear regressor for that model, which resulted in negative MSE gain vs the simple training mean baseline.
   * Dynamically injected the target-specific `line_column` to the `feature_cols` list inside `walk_forward_regress_predict` before training the `RidgeCV` model, so it has access to its correct anchoring total line.

3. **Test Constraints & Assertion Fixes:**
   * Updated `test_models.py` mock datasets to ensure 30 games per week are represented (instead of 15) to maintain the minimum labeled outcome training size necessary to avoid skipped folds.
   * Updated mock predictions features output assertions to reflect the restricted `home_win` column subsets instead of all features.

## Results
- **Mypy:** `Success: no issues found`
- **Ruff:** `All checks passed!`
- **Secret Scan:** `secret_scan_findings=0`
- **Tests Coverage:** `>= 80% (Actual: ~84.2%)`

## Conclusion (historical; corrected 2026-10-06)
At the time this note claimed "full predictive operational status" and that all 15
targets were promoted. **That claim was wrong and is retracted.** Later
point-in-time remediation and the 2026-10-05/2026-10-06 immutable-replay bake-offs
show no target beats its no-vig market baseline. Current, authoritative state: all
15 cells run `independent:curated_ridge` and **staking remains `PASS`** (no betting
edge). See [MODEL_AND_FEATURE_REVIEW_2026-10-05.md](MODEL_AND_FEATURE_REVIEW_2026-10-05.md).
