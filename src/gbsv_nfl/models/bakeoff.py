"""Walk-forward bake-off of candidate learners against the production configuration.

Every variant is evaluated on the SAME production feature frame (``features.json`` from a
pipeline run) with the SAME walk-forward folds and the SAME promotion gates. The output
is a machine-readable comparison; nothing here changes production. A variant may only be
adopted for a cell when it beats ``curated_ridge`` on the gate metrics recorded here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.models.baseline import (
    REGRESSION_TARGETS,
    FoldSkip,
    walk_forward_regress_predict,
    walk_forward_train_predict,
)
from gbsv_nfl.models.learners import CURATED_RIDGE, REGRESSION_LEARNERS
from gbsv_nfl.models.quality import (
    classification_quality_metrics,
    promote_classification_quality,
    regression_quality_metrics,
    strict_regression_promotion,
)
from gbsv_nfl.models.score_distribution import (
    SEGMENT_SCORE_COLUMNS,
    walk_forward_joint_score_predict,
)

ALL_TARGETS: tuple[str, ...] = (
    "home_win",
    "home_cover",
    "over",
    "home_win_1h",
    "home_cover_1h",
    "over_1h",
    "home_win_1q",
    "home_cover_1q",
    "over_1q",
    "away_team_total_1q",
    "home_team_total_1q",
    "away_team_total_1h",
    "home_team_total_1h",
    "away_team_total",
    "home_team_total",
)

PRODUCTION_VARIANT = f"independent:{CURATED_RIDGE}"

# Per-cell production variant. Change an entry ONLY with a bakeoff.json verdict showing the
# challenger passes the gate and strictly beats the previous variant (see ``_verdict``).
PRODUCTION_VARIANTS: dict[str, str] = {target: PRODUCTION_VARIANT for target in ALL_TARGETS}


def predict_target_with_variant(
    df: pd.DataFrame,
    target: str,
    *,
    fold_skips: list[FoldSkip],
    variants: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Walk-forward predictions for ``target`` using its configured production variant."""
    variant = (variants or PRODUCTION_VARIANTS).get(target, PRODUCTION_VARIANT)
    family, _, learner = variant.partition(":")
    if family == "joint":
        segment = target.rsplit("_", 1)[1] if target.endswith(("_1h", "_1q")) else "fg"
        joint = walk_forward_joint_score_predict(
            df, segment, fold_skips=fold_skips, learner=learner
        )
        return joint[target]
    if family != "independent":
        raise ValueError(f"unknown variant family {family!r} for target {target!r}")
    # Resolve through the module at call time so test patches on ``baseline`` apply.
    from gbsv_nfl.models import baseline

    if target in REGRESSION_TARGETS:
        return baseline.walk_forward_regress_predict(
            df, target, fold_skips=fold_skips, learner=learner
        )
    if learner != CURATED_RIDGE:
        raise ValueError(f"classification target {target!r} has one production learner")
    return baseline.walk_forward_train_predict(df, target, fold_skips=fold_skips)


def _hit_rate_vs_line(predictions: list[dict[str, Any]]) -> tuple[float | None, int]:
    """Share of priced predictions whose side matched the realised outcome vs the line."""
    hits = 0
    n = 0
    for row in predictions:
        side = row.get("side")
        line = row.get("line_used")
        outcome = row.get("outcome_actual")
        if side is None or line is None or not isinstance(outcome, (int, float)):
            continue
        kind = row.get("regression_kind")
        if kind == "spread":
            margin = float(outcome) + float(line)  # home margin + home handicap
            if margin == 0.0:
                continue
            won = (margin > 0.0) == (side == "home")
        else:
            diff = float(outcome) - float(line)
            if diff == 0.0:
                continue
            won = (diff > 0.0) == (side == "over")
        hits += int(won)
        n += 1
    return (hits / n if n else None), n


def _summarise(
    target: str, predictions: list[dict[str, Any]], skips: list[FoldSkip]
) -> dict[str, Any]:
    if target.startswith("home_win"):
        quality, blockers = promote_classification_quality(
            predictions, require_market_baseline=True
        )
        metrics = classification_quality_metrics(predictions)
        hit, hit_n = None, 0
    else:
        quality, blockers = strict_regression_promotion(predictions)
        metrics = regression_quality_metrics(predictions)
        hit, hit_n = _hit_rate_vs_line(predictions)
    return {
        "model_quality": quality,
        "quality_blockers": list(blockers),
        "metrics": metrics,
        "hit_rate_vs_line": hit,
        "hit_rate_n": hit_n,
        "prediction_count": len(predictions),
        "fold_skip_count": len(skips),
    }


def run_bakeoff(
    df: pd.DataFrame,
    *,
    learners: tuple[str, ...] = REGRESSION_LEARNERS,
    include_joint: bool = True,
    targets: tuple[str, ...] = ALL_TARGETS,
) -> dict[str, Any]:
    """Return ``{target: {variant: summary}}`` plus a per-target verdict block."""
    results: dict[str, dict[str, Any]] = {t: {} for t in targets}

    # Independent per-cell fits (production shape) for each learner.
    for learner in learners:
        for target in targets:
            skips: list[FoldSkip] = []
            if target in REGRESSION_TARGETS:
                preds = walk_forward_regress_predict(df, target, fold_skips=skips, learner=learner)
            elif learner == CURATED_RIDGE:
                preds = walk_forward_train_predict(df, target, fold_skips=skips)
            else:
                continue  # moneyline has one production classifier; joint model adds the rest
            results[target][f"independent:{learner}"] = _summarise(target, preds, skips)

    # Joint bivariate score model per segment and learner.
    if include_joint:
        for learner in learners:
            for segment in SEGMENT_SCORE_COLUMNS:
                skips = []
                by_target = walk_forward_joint_score_predict(
                    df, segment, fold_skips=skips, learner=learner
                )
                for target, preds in by_target.items():
                    if target in results:
                        results[target][f"joint:{learner}"] = _summarise(target, preds, skips)

    verdicts = {target: _verdict(target, variants) for target, variants in results.items()}
    return {"targets": results, "verdicts": verdicts, "production_variant": PRODUCTION_VARIANT}


def _primary_metric(target: str, summary: dict[str, Any]) -> float | None:
    metrics = summary["metrics"]
    key = "skill_vs_market" if target.startswith("home_win") else "skill_vs_training_mean"
    value = metrics.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _verdict(target: str, variants: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pick the best variant ONLY if it strictly beats production on the gate metric.

    A challenger must (a) pass the promotion gate, (b) beat production's primary skill
    metric, and (c) for regression, not degrade 1-sigma coverage outside the gate band.
    Otherwise production is retained. Ties go to production.
    """
    prod = variants.get(PRODUCTION_VARIANT)
    prod_skill = _primary_metric(target, prod) if prod else None
    best_name = PRODUCTION_VARIANT
    best_skill = prod_skill if prod_skill is not None else float("-inf")
    for name, summary in variants.items():
        if name == PRODUCTION_VARIANT or summary["quality_blockers"]:
            continue
        skill = _primary_metric(target, summary)
        if skill is None or skill <= best_skill:
            continue
        best_name, best_skill = name, skill
    return {
        "production_skill": prod_skill,
        "production_promoted": bool(prod and not prod["quality_blockers"]),
        "recommended_variant": best_name,
        "recommended_skill": best_skill if best_skill != float("-inf") else None,
        "changed": best_name != PRODUCTION_VARIANT,
    }


def load_feature_frame(pipeline_dir: Path) -> pd.DataFrame:
    path = pipeline_dir / "features.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_json(path)


def write_bakeoff(payload: dict[str, Any], out_path: Path) -> None:
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def render_table(payload: dict[str, Any]) -> str:
    lines = [
        f"{'target':22s} {'variant':28s} {'quality':38s} "
        f"{'skill':>8s} {'cov1s':>6s} {'hit':>6s} {'n':>5s}",
    ]
    for target, variants in payload["targets"].items():
        for name, summary in variants.items():
            m = summary["metrics"]
            skill = _primary_metric(target, summary)
            cov = m.get("coverage_1sigma")
            hit = summary.get("hit_rate_vs_line")
            lines.append(
                f"{target:22s} {name:28s} {summary['model_quality']:38s} "
                f"{(f'{skill:+.4f}' if skill is not None else '-'):>8s} "
                f"{(f'{cov:.3f}' if isinstance(cov, float) else '-'):>6s} "
                f"{(f'{hit:.3f}' if isinstance(hit, float) else '-'):>6s} "
                f"{summary.get('hit_rate_n') or m.get('labeled_rows') or 0:>5d}"
            )
        v = payload["verdicts"][target]
        lines.append(
            f"  -> {'CHANGE' if v['changed'] else 'keep'}: {v['recommended_variant']}"
            f" (prod skill {v['production_skill']}, best {v['recommended_skill']})"
        )
    return "\n".join(lines)
