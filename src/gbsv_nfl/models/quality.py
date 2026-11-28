"""Machine-readable out-of-time quality metrics and strict promotion gates."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import pandas as pd
import sklearn.metrics as skmetrics  # type: ignore[import-untyped]

from gbsv_nfl.features.schedule_strength import expected_calibration_error
from gbsv_nfl.models.baseline import (
    REGRESSION_CANDIDATE_QUALITY,
    REGRESSION_STUB_QUALITY,
    promote_regression_quality,
)

CLASSIFICATION_STUB_QUALITY = "walk_forward_logistic_stub"
CLASSIFICATION_CANDIDATE_QUALITY = "candidate_v3_context_market_injury_h2h_market_anchor"


def classification_quality_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [
        row
        for row in predictions
        if row.get("actual") in (0, 1)
        and _probability(row.get("p_calibrated")) is not None
        and _probability(row.get("train_positive_rate")) is not None
    ]
    metrics: dict[str, Any] = {
        "prediction_rows": len(predictions),
        "labeled_rows": len(labeled),
        "logloss_model": None,
        "logloss_constant": None,
        "skill_vs_constant": None,
        "brier_model": None,
        "calibration_error": None,
        "market_rows": 0,
        "logloss_market": None,
        "skill_vs_market": None,
        "validation_status": "no_labeled_rows" if not labeled else "computed",
    }
    if not labeled:
        return metrics
    try:
        actual = [int(row["actual"]) for row in labeled]
        model = [float(row["p_calibrated"]) for row in labeled]
        constant = [float(row["train_positive_rate"]) for row in labeled]
        model_logloss = float(skmetrics.log_loss(actual, model, labels=[0, 1]))
        constant_logloss = float(skmetrics.log_loss(actual, constant, labels=[0, 1]))
        metrics.update(
            {
                "logloss_model": model_logloss,
                "logloss_constant": constant_logloss,
                "skill_vs_constant": 1.0 - model_logloss / constant_logloss,
                "brier_model": float(skmetrics.brier_score_loss(actual, model)),
                "calibration_error": expected_calibration_error(
                    pd.Series(actual), pd.Series(model)
                ),
                "validation_status": "computed",
            }
        )
    except Exception as error:
        metrics["validation_status"] = f"metric_computation_failed: {type(error).__name__}"
        metrics["validation_error"] = str(error)
    market_rows = [
        row for row in labeled if _probability(row.get("market_home_prob_novig")) is not None
    ]
    metrics["market_rows"] = len(market_rows)
    if market_rows:
        market_actual = [int(row["actual"]) for row in market_rows]
        market_model = [float(row["p_calibrated"]) for row in market_rows]
        market = [float(row["market_home_prob_novig"]) for row in market_rows]
        market_model_logloss = float(
            skmetrics.log_loss(market_actual, market_model, labels=[0, 1])
        )
        market_logloss = float(
            skmetrics.log_loss(market_actual, market, labels=[0, 1])
        )
        metrics["logloss_market"] = market_logloss
        metrics["skill_vs_market"] = 1.0 - market_model_logloss / market_logloss
    return metrics


def promote_classification_quality(
    predictions: list[dict[str, Any]],
    *,
    require_market_baseline: bool,
    min_prediction_rows: int = 200,
    min_labeled_rows: int = 100,
    max_logloss: float = 0.90,
) -> tuple[str, tuple[str, ...]]:
    metrics = classification_quality_metrics(predictions)
    blockers: list[str] = []
    if metrics["prediction_rows"] < min_prediction_rows:
        blockers.append(
            f"insufficient prediction rows: {metrics['prediction_rows']} < {min_prediction_rows}"
        )
    if metrics["labeled_rows"] < min_labeled_rows:
        blockers.append(
            f"insufficient labeled rows: {metrics['labeled_rows']} < {min_labeled_rows}"
        )
    model_logloss = metrics["logloss_model"]
    skill_constant = metrics["skill_vs_constant"]
    if not isinstance(model_logloss, float) or not math.isfinite(model_logloss):
        blockers.append("classification logloss is unavailable")
    elif model_logloss > max_logloss:
        blockers.append(f"logloss gate failed: {model_logloss:.4f} > {max_logloss}")
    if not isinstance(skill_constant, float) or skill_constant <= 0.0:
        blockers.append(f"no skill over constant training-rate baseline: {skill_constant!r}")
    if require_market_baseline:
        if metrics["market_rows"] < min_labeled_rows:
            blockers.append(
                "insufficient no-vig market baseline rows: "
                f"{metrics['market_rows']} < {min_labeled_rows}"
            )
        market_skill = metrics["skill_vs_market"]
        if not isinstance(market_skill, float) or market_skill <= 0.0:
            blockers.append(f"no skill over no-vig market baseline: {market_skill!r}")
    if blockers:
        return CLASSIFICATION_STUB_QUALITY, tuple(dict.fromkeys(blockers))
    return CLASSIFICATION_CANDIDATE_QUALITY, ()


def regression_quality_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [
        row
        for row in predictions
        if all(
            isinstance(row.get(key), (int, float))
            and math.isfinite(float(row[key]))
            for key in ("outcome_actual", "mu", "sigma", "train_outcome_mean")
        )
    ]
    metrics: dict[str, Any] = {
        "prediction_rows": len(predictions),
        "scored_rows": len(scored),
        "rmse_model": None,
        "rmse_training_mean": None,
        "skill_vs_training_mean": None,
        "mae_model": None,
        "coverage_1sigma": None,
        "mse_gain_mean": None,
        "mse_gain_lower_95": None,
        "priced_market_rows": 0,
        "direct_market_line_rows": 0,
        "schedule_close_line_rows": 0,
        "validation_status": "no_scored_rows" if not scored else "computed",
    }
    priced = [
        row
        for row in predictions
        if isinstance(row.get("line_used"), (int, float))
        and math.isfinite(float(row["line_used"]))
    ]
    metrics["priced_market_rows"] = len(priced)
    metrics["direct_market_line_rows"] = sum(
        bool(row.get("line_provenance_complete")) for row in priced
    )
    metrics["schedule_close_line_rows"] = sum(
        row.get("line_source") == "schedule_close" for row in priced
    )
    if not scored:
        return metrics
    try:
        model_errors = [float(row["outcome_actual"]) - float(row["mu"]) for row in scored]
        mean_errors = [
            float(row["outcome_actual"]) - float(row["train_outcome_mean"])
            for row in scored
        ]
        rmse_model = math.sqrt(sum(value * value for value in model_errors) / len(scored))
        rmse_mean = math.sqrt(sum(value * value for value in mean_errors) / len(scored))
        mse_gains = [
            baseline * baseline - model * model
            for baseline, model in zip(mean_errors, model_errors, strict=True)
        ]
        mean_gain = sum(mse_gains) / len(mse_gains)
        gain_variance = sum((value - mean_gain) ** 2 for value in mse_gains) / max(
            len(mse_gains) - 1, 1
        )
        gain_lower_95 = mean_gain - 1.96 * math.sqrt(gain_variance / len(mse_gains))
        within = sum(
            abs(float(row["outcome_actual"]) - float(row["mu"])) <= float(row["sigma"])
            for row in scored
        )
        metrics.update(
            {
                "rmse_model": rmse_model,
                "rmse_training_mean": rmse_mean,
                "skill_vs_training_mean": (
                    1.0 - rmse_model / rmse_mean if rmse_mean > 0.0 else None
                ),
                "mae_model": sum(abs(value) for value in model_errors) / len(scored),
                "coverage_1sigma": within / len(scored),
                "mse_gain_mean": mean_gain,
                "mse_gain_lower_95": gain_lower_95,
                "validation_status": "computed",
            }
        )
    except Exception as error:
        metrics["validation_status"] = f"metric_computation_failed: {type(error).__name__}"
        metrics["validation_error"] = str(error)
    return metrics


def strict_regression_promotion(
    predictions: list[dict[str, Any]],
) -> tuple[str, tuple[str, ...]]:
    quality, blockers = promote_regression_quality(predictions)
    if quality not in {REGRESSION_STUB_QUALITY, REGRESSION_CANDIDATE_QUALITY}:
        raise ValueError(f"unexpected regression quality label: {quality}")
    return quality, blockers


# --- Opening-line CLV gate (ADR_CLV_BENCHMARK_METHODOLOGY, Option B) -------------------
#
# Pre-registered, additive OR-path. A target that fails the closing-line check may still
# promote iff ALL hold on forward same-book two-sided no-vig CLV for that exact cell:
#   1. games_scored >= CLV_GATE_MIN_GAMES
#   2. one-sided 95% BCa-bootstrap LOWER bound on mean signed CLV > 0
#   3. beat_close_rate >= CLV_GATE_MIN_BEAT_RATE
# The closing-line check itself is never modified. Constants are pre-registered; do not
# tune them to make a cell pass.

CLV_GATE_MIN_GAMES = 200
CLV_GATE_MIN_BEAT_RATE = 0.50
CLV_GATE_BOOTSTRAP_RESAMPLES = 10_000
CLV_GATE_CONFIDENCE = 0.95
CLV_GATE_SEED = 20261001
CLV_CANDIDATE_QUALITY = "candidate_v4_forward_clv_gate"


def bca_lower_bound(
    values: list[float],
    *,
    confidence: float = CLV_GATE_CONFIDENCE,
    resamples: int = CLV_GATE_BOOTSTRAP_RESAMPLES,
    seed: int = CLV_GATE_SEED,
) -> float:
    """One-sided lower BCa bootstrap bound on the mean of ``values``.

    Bias-corrected and accelerated (Efron). Falls back to the percentile bound when the
    acceleration denominator or bias term is degenerate (all-equal resamples).
    """
    import numpy as np

    normal = NormalDist()
    data = np.asarray(values, dtype=float)
    n = data.size
    if n < 2:
        raise ValueError("BCa bound requires at least two observations")
    rng = np.random.default_rng(seed)
    theta_hat = float(data.mean())
    idx = rng.integers(0, n, size=(resamples, n))
    boot = data[idx].mean(axis=1)
    # Bias correction.
    prop_below = float((boot < theta_hat).mean())
    if prop_below <= 0.0 or prop_below >= 1.0:
        return float(np.quantile(boot, 1.0 - confidence))
    z0 = float(normal.inv_cdf(prop_below))
    # Acceleration via jackknife.
    total = data.sum()
    jack = (total - data) / (n - 1)
    jack_mean = jack.mean()
    diffs = jack_mean - jack
    denom = 6.0 * float((diffs**2).sum()) ** 1.5
    accel = float((diffs**3).sum()) / denom if denom > 0.0 else 0.0
    z_alpha = float(normal.inv_cdf(1.0 - confidence))
    adj = z0 + (z0 + z_alpha) / (1.0 - accel * (z0 + z_alpha))
    alpha_adj = float(normal.cdf(adj))
    alpha_adj = min(max(alpha_adj, 0.0), 1.0)
    return float(np.quantile(boot, alpha_adj))


def clv_gate_metrics(clv_values: list[float]) -> dict[str, Any]:
    """Inputs and outcome of the forward CLV gate for one target (auditable block)."""
    scored = [float(v) for v in clv_values if isinstance(v, (int, float)) and math.isfinite(v)]
    metrics: dict[str, Any] = {
        "games_scored": len(scored),
        "min_games": CLV_GATE_MIN_GAMES,
        "mean_signed_clv": None,
        "lower_95_bca": None,
        "beat_close_rate": None,
        "min_beat_close_rate": CLV_GATE_MIN_BEAT_RATE,
        "passed": False,
        "blockers": [],
    }
    blockers: list[str] = []
    if len(scored) < CLV_GATE_MIN_GAMES:
        blockers.append(
            f"insufficient forward CLV games: {len(scored)} < {CLV_GATE_MIN_GAMES}"
        )
    if len(scored) >= 2:
        mean_clv = sum(scored) / len(scored)
        lower = bca_lower_bound(scored)
        beat_rate = sum(1 for v in scored if v > 0.0) / len(scored)
        metrics["mean_signed_clv"] = mean_clv
        metrics["lower_95_bca"] = lower
        metrics["beat_close_rate"] = beat_rate
        if lower <= 0.0:
            blockers.append(
                f"BCa lower-95 bound on mean signed CLV not positive: {lower:.5f}"
            )
        if beat_rate < CLV_GATE_MIN_BEAT_RATE:
            blockers.append(
                f"beat-close rate {beat_rate:.3f} < {CLV_GATE_MIN_BEAT_RATE}"
            )
    else:
        blockers.append("fewer than two forward CLV observations")
    metrics["blockers"] = blockers
    metrics["passed"] = not blockers
    return metrics


def promote_clv_quality(clv_values: list[float]) -> tuple[str | None, dict[str, Any]]:
    """Return ``(quality_label_or_None, clv_gate_block)``.

    ``None`` means the CLV path does not promote; the caller keeps the closing-line
    verdict. Never weakens a closing-line pass.
    """
    metrics = clv_gate_metrics(clv_values)
    return (CLV_CANDIDATE_QUALITY if metrics["passed"] else None), metrics


def _probability(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 < parsed < 1.0:
        return None
    return parsed
