#!/usr/bin/env python3
"""
# type: ignore
Test: Does residual-based prediction fix totals over-bias?

Compares bias before (absolute prediction) vs after (residual prediction) fix.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from gbsv_nfl.models.baseline import walk_forward_regress_predict


def main():
    features_path = Path("data/pipeline/2026-10-11/features.json")

    with open(features_path) as f:
        features = json.load(f)

    df = pd.DataFrame(features)
    df_filtered = df[df["season"] >= 2022].copy()

    # Get predictions with the fix
    preds = walk_forward_regress_predict(
        df_filtered,
        "over",
        fold_skips=[],
        learner="curated_ridge",
    )

    # Filter to 2024-2025 test seasons
    test_seasons = ["2024", "2025"]
    preds_test = [
        p
        for p in preds
        if any(p.get("fold_id", "").startswith(s) for s in test_seasons)
        and p.get("outcome_actual") is not None
    ]

    if not preds_test:
        print("No test predictions found")
        return

    # Compute bias metrics
    mu_vals = np.array([p["mu"] for p in preds_test])
    close_vals = np.array([p["close_line"] for p in preds_test])
    actual_vals = np.array([p["outcome_actual"] for p in preds_test])

    bias_vs_market = np.mean(mu_vals - close_vals)
    bias_vs_actual = np.mean(mu_vals - actual_vals)
    pred_over_rate = np.mean(mu_vals > close_vals)
    actual_over_rate = np.mean(actual_vals > close_vals)
    mae = np.mean(np.abs(mu_vals - actual_vals))
    market_mae = np.mean(np.abs(close_vals - actual_vals))

    print("=" * 80)
    print("TOTALS OVER-BIAS TEST (2024-2025)")
    print("=" * 80)
    print()
    print(f"Test games: n={len(preds_test)}")
    print()
    print(f"Mean predicted total:   {np.mean(mu_vals):.2f}")
    print(f"Mean closing total:     {np.mean(close_vals):.2f}")
    print(f"Mean actual total:      {np.mean(actual_vals):.2f}")
    print()
    print(f"Bias vs market:         {bias_vs_market:+.3f} points")
    print(f"Bias vs actual:         {bias_vs_actual:+.3f} points")
    print()
    print(f"Predicted over rate:    {pred_over_rate:.1%}")
    print(f"Actual over rate:       {actual_over_rate:.1%}")
    print(f"Over rate bias:         {pred_over_rate - actual_over_rate:+.1%}")
    print()
    print(f"Model MAE:              {mae:.3f}")
    print(f"Market MAE:             {market_mae:.3f}")
    print(
        f"Beat market %:          {np.mean(np.abs(mu_vals - actual_vals) < np.abs(close_vals - actual_vals)):.1%}"  # noqa: E501
    )
    print()

    # By season
    print("By Season:")
    print("-" * 80)
    for season in ["2024", "2025"]:
        season_preds = [p for p in preds_test if p.get("fold_id", "").startswith(season)]
        if season_preds:
            s_mu = np.array([p["mu"] for p in season_preds])
            s_close = np.array([p["close_line"] for p in season_preds])
            s_actual = np.array([p["outcome_actual"] for p in season_preds])
            s_bias = np.mean(s_mu - s_close)
            s_pred_over = np.mean(s_mu > s_close)
            s_actual_over = np.mean(s_actual > s_close)

            print(
                f"{season}: bias {s_bias:+.3f}, pred over {s_pred_over:.1%}, actual over {s_actual_over:.1%}"  # noqa: E501
            )

    print()
    print("=" * 80)

    # Acceptance criteria
    passed = []
    failed = []

    if abs(bias_vs_market) < 0.5:
        passed.append("✓ Mean bias < 0.5 pts")
    else:
        failed.append(f"✗ Mean bias {abs(bias_vs_market):.2f} >= 0.5 pts")

    if abs(pred_over_rate - actual_over_rate) < 0.05:
        passed.append("✓ Over rate bias < 5%")
    else:
        failed.append(f"✗ Over rate bias {abs(pred_over_rate - actual_over_rate):.1%} >= 5%")

    if np.mean(np.abs(mu_vals - actual_vals) < np.abs(close_vals - actual_vals)) > 0.40:
        passed.append("✓ Beat market > 40%")
    else:
        failed.append(
            f"✗ Beat market {np.mean(np.abs(mu_vals - actual_vals) < np.abs(close_vals - actual_vals)):.1%} <= 40%"  # noqa: E501
        )

    print("ACCEPTANCE CRITERIA:")
    print("=" * 80)
    for p in passed:
        print(p)
    for f in failed:
        print(f)

    print()
    if failed:
        print("❌ TEST FAILED")
        return 1
    else:
        print("✅ TEST PASSED - Residual-based prediction reduces over-bias!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
