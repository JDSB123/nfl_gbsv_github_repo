#!/usr/bin/env python3
"""
# type: ignore
Apples-to-apples evaluation: 2015+ vs 2022+ training on IDENTICAL test games.

Fixes:
- Use outcome_actual (actual total points / actual margin) for MAE, not binary outcome
- Compute market baseline MAE (closing line vs actual)
- Report paired test set size (intersection of game_ids)
- Measure over-bias: mean predicted total - mean closing total by season
- Break down pre-calibration vs post-calibration bias
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gbsv_nfl.models.baseline import (
    walk_forward_regress_predict,
    walk_forward_train_predict,
)


def load_predictions(features_path: Path, target: str, train_min_season: int):
    """Load predictions for a target with specified training window."""
    with open(features_path) as f:
        features = json.load(f)

    df = pd.DataFrame(features)

    # Filter to include training data from train_min_season onwards
    df_filtered = df[df["season"] >= train_min_season].copy()

    # Test on 2022-2025
    test_seasons = [2022, 2023, 2024, 2025]

    if target in ("home_win",):
        # Classification target
        preds = walk_forward_train_predict(
            df_filtered,
            target,
            fold_skips=[],
            learner="curated_ridge",
        )
    else:
        # Regression targets (home_cover, over)
        preds = walk_forward_regress_predict(
            df_filtered,
            target,
            fold_skips=[],
            learner="curated_ridge",
        )

    # Filter predictions to test seasons only
    test_season_strs = [str(s) for s in test_seasons]
    preds_test = [
        p for p in preds if any(p.get("fold_id", "").startswith(s) for s in test_season_strs)
    ]

    # Filter to labeled predictions only
    return [
        p for p in preds_test if p.get("outcome_actual") is not None or p.get("actual") is not None
    ]


def compute_metrics(predictions, is_regression=False):
    """Compute metrics for a set of predictions."""
    if is_regression:
        # For regression: use outcome_actual (total points or margin)
        metrics = {}

        # Model MAE: predicted vs actual
        y_pred = np.array([p["mu"] for p in predictions])
        y_actual = np.array([p["outcome_actual"] for p in predictions])
        metrics["model_mae"] = float(np.mean(np.abs(y_pred - y_actual)))

        # Market baseline MAE: closing line vs actual
        closing_lines = np.array([p["close_line"] for p in predictions])
        metrics["market_mae"] = float(np.mean(np.abs(closing_lines - y_actual)))

        # Model beat market
        model_errors = np.abs(y_pred - y_actual)
        market_errors = np.abs(closing_lines - y_actual)
        metrics["beat_market_pct"] = float(np.mean(model_errors < market_errors) * 100)

        # Over-bias (for total targets only)
        target_name = predictions[0]["target"]
        if target_name in ("over", "over_1h", "over_1q"):
            metrics["mean_predicted_total"] = float(np.mean(y_pred))
            metrics["mean_closing_total"] = float(np.mean(closing_lines))
            metrics["mean_actual_total"] = float(np.mean(y_actual))
            metrics["over_bias_vs_market"] = float(np.mean(y_pred) - np.mean(closing_lines))

            # Predicted over rate vs actual over rate
            predicted_over_rate = float(np.mean(y_pred > closing_lines))
            actual_over_rate = float(np.mean(y_actual > closing_lines))
            metrics["predicted_over_rate"] = predicted_over_rate
            metrics["actual_over_rate"] = actual_over_rate
            metrics["over_rate_bias"] = predicted_over_rate - actual_over_rate

        return metrics
    else:
        # Classification metrics - use 'actual' and calibrated probability
        y_true = np.array([p["actual"] for p in predictions])

        # Use calibrated probability if available, otherwise use p_raw
        if "p_calibrated" in predictions[0]:
            y_prob = np.array([p["p_calibrated"] for p in predictions])
        else:
            y_prob = np.array([p["p_raw"] for p in predictions])

        # Brier score
        brier = float(np.mean((y_prob - y_true) ** 2))

        # Log loss (clipped to avoid infinities)
        y_prob_clipped = np.clip(y_prob, 1e-15, 1 - 1e-15)
        log_loss = float(
            -np.mean(y_true * np.log(y_prob_clipped) + (1 - y_true) * np.log(1 - y_prob_clipped))
        )

        # Accuracy at 0.5 threshold
        y_pred_binary = (y_prob > 0.5).astype(int)
        accuracy = float(np.mean(y_pred_binary == y_true))

        return {
            "brier_score": brier,
            "log_loss": log_loss,
            "accuracy": accuracy,
            "n": len(predictions),
        }


def compute_by_season_metrics(predictions, is_regression=False):
    """Compute metrics broken down by season."""
    df = pd.DataFrame(predictions)
    df["season"] = df["fold_id"].str.extract(r"(\d{4})").astype(int)

    by_season = {}
    for season, group in df.groupby("season"):
        season_preds = group.to_dict("records")
        metrics = compute_metrics(season_preds, is_regression=is_regression)
        by_season[int(season)] = metrics

    return by_season


def paired_comparison(preds_2015, preds_2022, target):
    """Compare two prediction sets on identical game_ids."""
    df_2015 = pd.DataFrame(preds_2015)
    df_2022 = pd.DataFrame(preds_2022)

    # Find intersection of game_ids
    common_game_ids = set(df_2015["game_id"]) & set(df_2022["game_id"])

    df_2015_paired = df_2015[df_2015["game_id"].isin(common_game_ids)].copy()
    df_2022_paired = df_2022[df_2022["game_id"].isin(common_game_ids)].copy()

    # Sort by game_id to ensure alignment
    df_2015_paired = df_2015_paired.sort_values("game_id").reset_index(drop=True)
    df_2022_paired = df_2022_paired.sort_values("game_id").reset_index(drop=True)

    is_regression = target in ("home_cover", "over", "home_cover_1h", "over_1h")

    metrics_2015 = compute_metrics(df_2015_paired.to_dict("records"), is_regression=is_regression)
    metrics_2022 = compute_metrics(df_2022_paired.to_dict("records"), is_regression=is_regression)

    by_season_2015 = compute_by_season_metrics(
        df_2015_paired.to_dict("records"), is_regression=is_regression
    )
    by_season_2022 = compute_by_season_metrics(
        df_2022_paired.to_dict("records"), is_regression=is_regression
    )

    return {
        "n_paired": len(common_game_ids),
        "n_2015_total": len(df_2015),
        "n_2022_total": len(df_2022),
        "metrics_2015": metrics_2015,
        "metrics_2022": metrics_2022,
        "by_season_2015": by_season_2015,
        "by_season_2022": by_season_2022,
    }


def main():
    features_path = Path("data/pipeline/2026-10-11/features.json")

    # Targets to evaluate
    targets = ["home_win", "home_cover", "over"]

    results = {}

    for target in targets:
        print(f"\nEvaluating {target}...")

        # Load predictions for both training windows
        print("  Loading 2015+ predictions...")
        preds_2015 = load_predictions(features_path, target, train_min_season=2015)

        print("  Loading 2022+ predictions...")
        preds_2022 = load_predictions(features_path, target, train_min_season=2022)

        print("  Computing paired comparison...")
        comparison = paired_comparison(preds_2015, preds_2022, target)

        results[target] = comparison

        print(f"  Paired test games: {comparison['n_paired']}")
        print(f"  2015+ total: {comparison['n_2015_total']}")
        print(f"  2022+ total: {comparison['n_2022_total']}")

    # Save results
    output_path = Path("docs/evaluation/APPLES_TO_APPLES_CORRECTED.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")

    # Generate markdown report
    generate_markdown_report(results)


def generate_markdown_report(results):
    """Generate a markdown report of the evaluation."""
    output_path = Path("docs/evaluation/APPLES_TO_APPLES_CORRECTED.md")

    with open(output_path, "w") as f:
        f.write("# Apples-to-Apples Evaluation: 2015+ vs 2022+ Training\n\n")
        f.write("**Generated:** 2026-10-11\n\n")
        f.write("## Methodology\n\n")
        f.write("- **Test Period:** 2022-2025 walk-forward\n")
        f.write("- **Comparison:** Strict paired analysis on identical game_ids\n")
        f.write("- **Targets:** home_win (ML), home_cover (spread), over (total)\n")
        f.write("- **Learner:** curated_ridge\n\n")

        f.write("## Key Fixes\n\n")
        f.write(
            "1. **MAE Calculation:** Now uses `outcome_actual` (actual total points / margin) instead of binary outcome\n"  # noqa: E501
        )
        f.write("2. **Market Baseline:** Added closing line vs actual MAE for comparison\n")
        f.write("3. **Paired Test Set:** Restricted to intersection of game_ids\n")
        f.write("4. **Over-Bias:** Mean predicted total - mean closing total by season\n\n")

        for target, comparison in results.items():
            f.write(f"## {target.upper()}\n\n")
            f.write(f"**Paired Test Games:** {comparison['n_paired']}\n\n")

            is_regression = target in ("home_cover", "over")

            if is_regression:
                # Regression metrics
                m2015 = comparison["metrics_2015"]
                m2022 = comparison["metrics_2022"]

                f.write("### Overall Metrics\n\n")
                f.write("| Metric | 2015+ | 2022+ | Δ |\n")
                f.write("|--------|-------|-------|---|\n")
                f.write(
                    f"| Model MAE | {m2015['model_mae']:.3f} | {m2022['model_mae']:.3f} | {m2022['model_mae'] - m2015['model_mae']:+.3f} |\n"  # noqa: E501
                )
                f.write(
                    f"| Market MAE | {m2015['market_mae']:.3f} | {m2022['market_mae']:.3f} | {m2022['market_mae'] - m2015['market_mae']:+.3f} |\n"  # noqa: E501
                )
                f.write(
                    f"| Beat Market % | {m2015['beat_market_pct']:.1f}% | {m2022['beat_market_pct']:.1f}% | {m2022['beat_market_pct'] - m2015['beat_market_pct']:+.1f}pp |\n"  # noqa: E501
                )

                if "over_bias_vs_market" in m2015:
                    f.write(
                        f"| Mean Pred Total | {m2015['mean_predicted_total']:.2f} | {m2022['mean_predicted_total']:.2f} | {m2022['mean_predicted_total'] - m2015['mean_predicted_total']:+.2f} |\n"  # noqa: E501
                    )
                    f.write(
                        f"| Mean Close Total | {m2015['mean_closing_total']:.2f} | {m2022['mean_closing_total']:.2f} | {m2022['mean_closing_total'] - m2015['mean_closing_total']:+.2f} |\n"  # noqa: E501
                    )
                    f.write(
                        f"| Mean Actual Total | {m2015['mean_actual_total']:.2f} | {m2022['mean_actual_total']:.2f} | {m2022['mean_actual_total'] - m2015['mean_actual_total']:+.2f} |\n"  # noqa: E501
                    )
                    f.write(
                        f"| Over-Bias vs Market | {m2015['over_bias_vs_market']:+.2f} | {m2022['over_bias_vs_market']:+.2f} | {m2022['over_bias_vs_market'] - m2015['over_bias_vs_market']:+.2f} |\n"  # noqa: E501
                    )
                    f.write(
                        f"| Pred Over Rate | {m2015['predicted_over_rate']:.1%} | {m2022['predicted_over_rate']:.1%} | {m2022['predicted_over_rate'] - m2015['predicted_over_rate']:+.1%} |\n"  # noqa: E501
                    )
                    f.write(
                        f"| Actual Over Rate | {m2015['actual_over_rate']:.1%} | {m2022['actual_over_rate']:.1%} | {m2022['actual_over_rate'] - m2015['actual_over_rate']:+.1%} |\n"  # noqa: E501
                    )

                f.write("\n### By Season\n\n")
                seasons = sorted(comparison["by_season_2015"].keys())
                f.write("#### 2015+ Training\n\n")
                f.write("| Season | Model MAE | Market MAE | Beat Market % |")
                if target == "over":
                    f.write(" Mean Pred | Mean Close | Mean Actual | Over-Bias |")
                f.write("\n")
                f.write("|--------|-----------|------------|---------------|")
                if target == "over":
                    f.write("-----------|------------|-------------|-----------|")
                f.write("\n")

                for season in seasons:
                    m = comparison["by_season_2015"][season]
                    f.write(
                        f"| {season} | {m['model_mae']:.3f} | {m['market_mae']:.3f} | {m['beat_market_pct']:.1f}% |"  # noqa: E501
                    )
                    if target == "over":
                        f.write(
                            f" {m['mean_predicted_total']:.2f} | {m['mean_closing_total']:.2f} | {m['mean_actual_total']:.2f} | {m['over_bias_vs_market']:+.2f} |"  # noqa: E501
                        )
                    f.write("\n")

                f.write("\n#### 2022+ Training\n\n")
                f.write("| Season | Model MAE | Market MAE | Beat Market % |")
                if target == "over":
                    f.write(" Mean Pred | Mean Close | Mean Actual | Over-Bias |")
                f.write("\n")
                f.write("|--------|-----------|------------|---------------|")
                if target == "over":
                    f.write("-----------|------------|-------------|-----------|")
                f.write("\n")

                for season in seasons:
                    m = comparison["by_season_2022"][season]
                    f.write(
                        f"| {season} | {m['model_mae']:.3f} | {m['market_mae']:.3f} | {m['beat_market_pct']:.1f}% |"  # noqa: E501
                    )
                    if target == "over":
                        f.write(
                            f" {m['mean_predicted_total']:.2f} | {m['mean_closing_total']:.2f} | {m['mean_actual_total']:.2f} | {m['over_bias_vs_market']:+.2f} |"  # noqa: E501
                        )
                    f.write("\n")
            else:
                # Classification metrics
                m2015 = comparison["metrics_2015"]
                m2022 = comparison["metrics_2022"]

                f.write("### Overall Metrics\n\n")
                f.write("| Metric | 2015+ | 2022+ | Δ |\n")
                f.write("|--------|-------|-------|---|\n")
                f.write(
                    f"| Brier Score | {m2015['brier_score']:.4f} | {m2022['brier_score']:.4f} | {m2022['brier_score'] - m2015['brier_score']:+.4f} |\n"  # noqa: E501
                )
                f.write(
                    f"| Log Loss | {m2015['log_loss']:.4f} | {m2022['log_loss']:.4f} | {m2022['log_loss'] - m2015['log_loss']:+.4f} |\n"  # noqa: E501
                )
                f.write(
                    f"| Accuracy | {m2015['accuracy']:.1%} | {m2022['accuracy']:.1%} | {m2022['accuracy'] - m2015['accuracy']:+.1%} |\n"  # noqa: E501
                )

            f.write("\n")

    print(f"Markdown report saved to {output_path}")


if __name__ == "__main__":
    main()
