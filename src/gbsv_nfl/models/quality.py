"""Machine-readable out-of-time quality metrics and strict promotion gates."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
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
    }
    if not labeled:
        return metrics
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
        }
    )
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
    }
    if not scored:
        return metrics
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
        }
    )
    return metrics


def strict_regression_promotion(
    predictions: list[dict[str, Any]],
) -> tuple[str, tuple[str, ...]]:
    quality, blockers = promote_regression_quality(predictions)
    if quality not in {REGRESSION_STUB_QUALITY, REGRESSION_CANDIDATE_QUALITY}:
        raise ValueError(f"unexpected regression quality label: {quality}")
    return quality, blockers


def _probability(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 < parsed < 1.0:
        return None
    return parsed
