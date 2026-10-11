#!/usr/bin/env python3
"""Comprehensive model quality evaluation with bias detection.

Evaluates all 15 targets, detects systematic biases, compares against market,
and generates a detailed report with recommendations.
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def main() -> int:
    # Add src to path
    workspace = Path(__file__).parent.parent
    sys.path.insert(0, str(workspace / "src"))
    
    from gbsv_nfl.models.calibration_diagnostics import (
        compare_totals_vs_spreads_bias,
        detect_systematic_bias,
    )
    from gbsv_nfl.models.quality import (
        classification_quality_metrics,
        promote_classification_quality,
        regression_quality_metrics,
        strict_regression_promotion,
    )
    from gbsv_nfl.settings import get_settings
    
    settings = get_settings()
    data_dir = settings.gbsv_nfl_data_dir
    
    # Find latest pipeline directory
    pipeline_dirs = sorted((data_dir / "pipeline").glob("*"), reverse=True)
    if not pipeline_dirs:
        print("No pipeline directories found", file=sys.stderr)
        return 1
    
    latest_dir = pipeline_dirs[0]
    print(f"Evaluating: {latest_dir}")
    
    predictions_file = latest_dir / "predictions.json"
    if not predictions_file.exists():
        print(f"Predictions file not found: {predictions_file}", file=sys.stderr)
        return 1
    
    with predictions_file.open() as f:
        all_predictions = json.load(f)
    
    # Group by target
    by_target: dict[str, list[dict[str, Any]]] = {}
    for pred in all_predictions:
        target = pred.get("target")
        if target:
            by_target.setdefault(target, []).append(pred)
    
    print(f"\nFound {len(by_target)} targets, {len(all_predictions)} total predictions\n")
    
    # Classification targets (moneylines)
    ml_targets = [t for t in by_target if "win" in t.lower() or t.endswith("_ml")]
    
    # Regression targets (spreads, totals, team totals)
    regression_targets = [t for t in by_target if t not in ml_targets]
    
    results: dict[str, Any] = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "pipeline_dir": str(latest_dir),
        "total_predictions": len(all_predictions),
        "targets": {},
        "bias_analysis": {},
    }
    
    print("=" * 80)
    print("CLASSIFICATION TARGETS (Moneylines)")
    print("=" * 80)
    
    for target in sorted(ml_targets):
        preds = by_target[target]
        metrics = classification_quality_metrics(preds)
        quality, blockers = promote_classification_quality(
            preds, require_market_baseline=True, min_prediction_rows=100, min_labeled_rows=50
        )
        bias_diag = detect_systematic_bias(preds, target=target)
        
        results["targets"][target] = {
            "type": "classification",
            "quality": quality,
            "blockers": blockers,
            "metrics": metrics,
            "bias_diagnostics": bias_diag,
        }
        
        print(f"\n{target}:")
        print(f"  Quality: {quality}")
        pred_count = metrics['prediction_rows']
        labeled_count = metrics['labeled_rows']
        print(f"  Predictions: {pred_count}, Labeled: {labeled_count}")
        if metrics['logloss_model'] is not None:
            model_ll = metrics['logloss_model']
            const_ll = metrics['logloss_constant']
            print(f"  Log Loss: {model_ll:.4f} (vs constant {const_ll:.4f})")
            print(f"  Skill vs constant: {metrics['skill_vs_constant']:.4f}")
        if metrics['logloss_market'] is not None:
            print(f"  Log Loss vs Market: {metrics['logloss_market']:.4f}")
            print(f"  Skill vs market: {metrics['skill_vs_market']:.4f}")
        if bias_diag.get("overall_bias") is not None:
            print(f"  Bias: {bias_diag['overall_bias']:.4f} - {bias_diag['interpretation']}")
        if blockers:
            print(f"  Blockers: {', '.join(blockers)}")
    
    print("\n" + "=" * 80)
    print("REGRESSION TARGETS (Spreads, Totals, Team Totals)")
    print("=" * 80)
    
    for target in sorted(regression_targets):
        preds = by_target[target]
        metrics = regression_quality_metrics(preds)
        quality, blockers = strict_regression_promotion(preds)
        bias_diag = detect_systematic_bias(preds, target=target)
        
        results["targets"][target] = {
            "type": "regression",
            "quality": quality,
            "blockers": blockers,
            "metrics": metrics,
            "bias_diagnostics": bias_diag,
        }
        
        print(f"\n{target}:")
        print(f"  Quality: {quality}")
        print(f"  Predictions: {metrics['prediction_rows']}, Labeled: {metrics['labeled_rows']}")
        if metrics.get('mae') is not None:
            print(f"  MAE: {metrics['mae']:.3f}, RMSE: {metrics['rmse']:.3f}")
        if metrics.get('skill_vs_mean') is not None:
            print(f"  Skill vs mean: {metrics['skill_vs_mean']:.4f}")
        if metrics.get('coverage_1sigma') is not None:
            print(f"  1-sigma coverage: {metrics['coverage_1sigma']:.3f}")
        if bias_diag.get("overall_bias") is not None:
            print(f"  Bias: {bias_diag['overall_bias']:.4f} - {bias_diag['interpretation']}")
            if "over_50_pct" in bias_diag:
                pct = bias_diag['predicted_over_50_pct']
                count = bias_diag['predicted_over_50_count']
                total = bias_diag['labeled_count']
                print(f"  Predictions >50%: {pct:.1f}% ({count} of {total})")
        if blockers:
            print(f"  Blockers: {', '.join(blockers)}")
    
    # Cross-target bias analysis
    print("\n" + "=" * 80)
    print("BIAS COMPARISON ACROSS TARGET TYPES")
    print("=" * 80)
    
    bias_comparison = compare_totals_vs_spreads_bias(by_target)
    results["bias_analysis"] = bias_comparison
    
    print(f"\nTotals average bias: {bias_comparison.get('totals_avg_bias', 'N/A')}")
    print(f"Spreads average bias: {bias_comparison.get('spreads_avg_bias', 'N/A')}")
    print(f"Moneyline average bias: {bias_comparison.get('moneyline_avg_bias', 'N/A')}")
    
    totals_bias = bias_comparison.get("totals_avg_bias")
    if totals_bias is not None and abs(totals_bias) > 0.03:
        print("\n⚠️  WARNING: Totals show systematic bias > 3%")
        print("   Possible causes:")
        print("   - Training data label issues (verify home_score + away_score = total)")
        print("   - Feature leakage (check that no post-game data enters)")
        print("   - Model fitting issue (check regularization and sample weights)")
        print("   - Market line reference mismatch")
    
    # Save report
    report_path = latest_dir / "quality_evaluation_report.json"
    with report_path.open("w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nFull report saved to: {report_path}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
