#!/usr/bin/env python3
"""
Test: Does training on 2018+ reduce totals over-bias vs 2015+?
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gbsv_nfl.models.baseline import walk_forward_regress_predict


def compute_bias_metrics(preds, label=""):
    """Compute bias metrics for predictions."""
    mu_vals = np.array([p['mu'] for p in preds])
    close_vals = np.array([p['close_line'] for p in preds])
    actual_vals = np.array([p['outcome_actual'] for p in preds])
    
    bias_vs_market = np.mean(mu_vals - close_vals)
    bias_vs_actual = np.mean(mu_vals - actual_vals)
    pred_over_rate = np.mean(mu_vals > close_vals)
    actual_over_rate = np.mean(actual_vals > close_vals)
    mae = np.mean(np.abs(mu_vals - actual_vals))
    market_mae = np.mean(np.abs(close_vals - actual_vals))
    
    return {
        "label": label,
        "n": len(preds),
        "bias_vs_market": float(bias_vs_market),
        "bias_vs_actual": float(bias_vs_actual),
        "pred_over_rate": float(pred_over_rate),
        "actual_over_rate": float(actual_over_rate),
        "over_rate_bias": float(pred_over_rate - actual_over_rate),
        "mae": float(mae),
        "market_mae": float(market_mae),
    }


def main():
    features_path = Path("data/pipeline/2026-10-11/features.json")
    
    with open(features_path) as f:
        features = json.load(f)
    
    df = pd.DataFrame(features)
    
    test_seasons = ["2024", "2025"]
    
    results = {}
    
    for train_min in [2015, 2018, 2022]:
        print(f"\nTesting train_min_season={train_min}...")
        
        df_filtered = df[df["season"] >= train_min].copy()
        
        preds = walk_forward_regress_predict(
            df_filtered,
            "over",
            fold_skips=[],
            learner="curated_ridge",
        )
        
        # Filter to test seasons
        preds_test = [
            p for p in preds 
            if any(p.get("fold_id", "").startswith(s) for s in test_seasons) 
            and p.get("outcome_actual") is not None
        ]
        
        if not preds_test:
            print(f"  No test predictions found")
            continue
        
        # Overall metrics
        overall = compute_bias_metrics(preds_test, f"{train_min}+")
        results[train_min] = {"overall": overall, "by_season": {}}
        
        print(f"  n={overall['n']}")
        print(f"  Bias vs market: {overall['bias_vs_market']:+.3f}")
        print(f"  Over rate bias: {overall['over_rate_bias']:+.1%}")
        print(f"  MAE: {overall['mae']:.3f} (market: {overall['market_mae']:.3f})")
        
        # By season
        for season in test_seasons:
            season_preds = [p for p in preds_test if p.get("fold_id", "").startswith(season)]
            if season_preds:
                season_metrics = compute_bias_metrics(season_preds, f"{train_min}+ {season}")
                results[train_min]["by_season"][season] = season_metrics
    
    # Save results
    output_path = Path("docs/evaluation/TOTALS_TRAIN_WINDOW_TEST.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to {output_path}")
    
    # Summary comparison
    print("\n" + "=" * 80)
    print("SUMMARY: Bias vs Market (2024-2025)")
    print("=" * 80)
    for train_min in sorted(results.keys()):
        overall = results[train_min]["overall"]
        print(f"  {train_min}+: {overall['bias_vs_market']:+.3f} points (over rate bias {overall['over_rate_bias']:+.1%})")


if __name__ == "__main__":
    main()
