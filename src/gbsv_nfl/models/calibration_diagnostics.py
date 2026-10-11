"""Calibration diagnostics and bias detection for model predictions.

Identifies systematic biases in totals, spreads, and moneylines by comparing
predicted probabilities against actual outcomes across different bins.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def detect_systematic_bias(
    predictions: list[dict[str, Any]],
    *,
    target: str,
    probability_bins: int = 10,
) -> dict[str, Any]:
    """Detect systematic bias in predictions for a given target.
    
    Returns calibration by probability bin, overall bias, and directional lean statistics.
    """
    labeled = [
        row
        for row in predictions
        if row.get("actual") in (0, 1)
        and isinstance(row.get("p_calibrated"), (int, float))
        and 0.0 <= row["p_calibrated"] <= 1.0
    ]
    
    if not labeled:
        return {
            "target": target,
            "labeled_count": 0,
            "error": "no labeled predictions",
        }
    
    # Overall statistics
    actuals = [int(row["actual"]) for row in labeled]
    predicted_probs = [float(row["p_calibrated"]) for row in labeled]
    
    actual_rate = sum(actuals) / len(actuals)
    mean_predicted_prob = sum(predicted_probs) / len(predicted_probs)
    bias = mean_predicted_prob - actual_rate
    
    # Count directional predictions
    over_50_count = sum(1 for p in predicted_probs if p > 0.5)
    over_50_pct = 100.0 * over_50_count / len(predicted_probs)
    
    # Calibration by bin
    bin_edges = [i / probability_bins for i in range(probability_bins + 1)]
    bin_stats: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "sum_pred": 0.0, "sum_actual": 0}
    )
    
    for actual, pred in zip(actuals, predicted_probs, strict=True):
        bin_idx = min(int(pred * probability_bins), probability_bins - 1)
        bin_stats[bin_idx]["count"] += 1
        bin_stats[bin_idx]["sum_pred"] += pred
        bin_stats[bin_idx]["sum_actual"] += actual
    
    calibration_by_bin = []
    for i in range(probability_bins):
        if i in bin_stats and bin_stats[i]["count"] > 0:
            count = bin_stats[i]["count"]
            avg_pred = bin_stats[i]["sum_pred"] / count
            avg_actual = bin_stats[i]["sum_actual"] / count
            calibration_by_bin.append({
                "bin": i,
                "range": f"[{bin_edges[i]:.2f}, {bin_edges[i+1]:.2f})",
                "count": count,
                "mean_predicted": round(avg_pred, 4),
                "mean_actual": round(avg_actual, 4),
                "bias": round(avg_pred - avg_actual, 4),
            })
    
    return {
        "target": target,
        "labeled_count": len(labeled),
        "actual_positive_rate": round(actual_rate, 4),
        "mean_predicted_prob": round(mean_predicted_prob, 4),
        "overall_bias": round(bias, 4),
        "predicted_over_50_pct": round(over_50_pct, 2),
        "predicted_over_50_count": over_50_count,
        "calibration_by_bin": calibration_by_bin,
        "interpretation": _interpret_bias(bias, over_50_pct, target),
    }


def _interpret_bias(bias: float, over_50_pct: float, target: str) -> str:
    """Provide human-readable interpretation of bias."""
    if abs(bias) < 0.01:
        return "well-calibrated (bias < 1%)"
    
    direction = "over-predicting" if bias > 0 else "under-predicting"
    severity = "severe" if abs(bias) > 0.05 else "moderate" if abs(bias) > 0.02 else "slight"
    
    interpretation = f"{severity} {direction} ({abs(bias):.1%} bias)"
    
    if "over" in target.lower() and over_50_pct > 70.0:
        interpretation += f"; {over_50_pct:.0f}% of predictions favor OVER"
    elif "cover" in target.lower() and over_50_pct > 70.0:
        interpretation += f"; {over_50_pct:.0f}% of predictions favor home cover"
    
    return interpretation


def compare_totals_vs_spreads_bias(
    predictions_by_target: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Compare bias across different target types to identify systematic issues."""
    target_biases = {}
    
    for target, preds in predictions_by_target.items():
        diag = detect_systematic_bias(preds, target=target)
        if "error" not in diag:
            target_biases[target] = {
                "bias": diag["overall_bias"],
                "over_50_pct": diag["predicted_over_50_pct"],
                "interpretation": diag["interpretation"],
            }
    
    # Group by type
    totals_targets = [k for k in target_biases if "over" in k.lower() or "total" in k.lower()]
    spread_targets = [k for k in target_biases if "cover" in k.lower() or "spread" in k.lower()]
    ml_targets = [k for k in target_biases if "win" in k.lower() or "ml" in k.lower()]
    
    def avg_bias(targets: list[str]) -> float:
        if not targets:
            return 0.0
        biases = [target_biases[t]["bias"] for t in targets]
        return float(sum(biases) / len(biases))
    
    return {
        "totals_avg_bias": round(avg_bias(totals_targets), 4) if totals_targets else None,
        "spreads_avg_bias": round(avg_bias(spread_targets), 4) if spread_targets else None,
        "moneyline_avg_bias": round(avg_bias(ml_targets), 4) if ml_targets else None,
        "target_biases": target_biases,
        "totals_targets": totals_targets,
        "spread_targets": spread_targets,
        "ml_targets": ml_targets,
    }
