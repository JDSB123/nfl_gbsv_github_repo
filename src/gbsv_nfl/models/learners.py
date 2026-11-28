"""Pluggable regression learners for the walk-forward continuous-outcome models.

Every learner is fit on one walk-forward fold's standardized training frame and must
report an honest residual ``sigma``. Linear learners use the in-sample residual with a
degrees-of-freedom correction; the nonlinear learner uses inner cross-validated
residuals because its in-sample residuals are optimistically small.

``CURATED_RIDGE`` is the production default; the others exist so the bake-off harness
(``gbsv-nfl models bakeoff``) can compare them under identical folds. A learner is only
ever promoted to production for a target on recorded bake-off evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore[import-untyped]
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV  # type: ignore[import-untyped]
from sklearn.model_selection import KFold, cross_val_predict  # type: ignore[import-untyped]

CURATED_RIDGE = "curated_ridge"
CORE_CONTEXT_RIDGE = "core_context_ridge"
PBP_AUGMENTED_RIDGE = "pbp_augmented_ridge"
CROSS_SEASON_RIDGE = "cross_season_ridge"
FULL_RIDGE = "full_ridge"
LASSO_SELECT_RIDGE = "lasso_select_ridge"
GBM_FULL = "gbm_full"
ELASTIC_NET = "elastic_net"

REGRESSION_LEARNERS: tuple[str, ...] = (
    CURATED_RIDGE,
    PBP_AUGMENTED_RIDGE,
    CROSS_SEASON_RIDGE,
    FULL_RIDGE,
    LASSO_SELECT_RIDGE,
    GBM_FULL,
    ELASTIC_NET,
)

RIDGE_ALPHA_GRID: tuple[float, ...] = tuple(10.0 ** (k / 5.0) for k in range(26))
# Learners that consume the full rich feature set instead of the curated list.
FULL_FEATURE_LEARNERS: frozenset[str] = frozenset(
    {FULL_RIDGE, LASSO_SELECT_RIDGE, GBM_FULL, ELASTIC_NET}
)
# A narrow feature-route challenger: curated inputs plus completed-game PBP rates.
# It remains distinct from broad full-feature candidates so bake-offs can evaluate the
# named PBP signal family without confounding every research-only column.
PBP_AUGMENTED_FEATURE_LEARNERS: frozenset[str] = frozenset({PBP_AUGMENTED_RIDGE})
# Curated inputs plus cross-season recency-weighted EPA so early-season rows carry a real
# prior instead of the league mean. Evaluated as a distinct named route in the bake-off.
CROSS_SEASON_FEATURE_LEARNERS: frozenset[str] = frozenset({CROSS_SEASON_RIDGE})


@dataclass(frozen=True, slots=True)
class FittedRegressor:
    learner: str
    mu_test: np.ndarray
    sigma: float
    selected_columns: tuple[str, ...]
    details: dict[str, Any]
    train_residuals: np.ndarray


def _dof_sigma(residuals: np.ndarray, n_params: int) -> float:
    dof = max(len(residuals) - n_params - 1, 1)
    return float(math.sqrt(float((residuals**2).sum()) / dof))


def fit_regressor(
    learner: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    *,
    sample_weight: np.ndarray,
    always_keep: tuple[str, ...] = (),
) -> FittedRegressor:
    """Fit ``learner`` on one fold and return test-set means with an honest sigma.

    ``always_keep`` columns (market anchors / the priced line) are never dropped by the
    selection learner so the model stays anchored to the quoted market.
    """
    if learner not in REGRESSION_LEARNERS:
        raise KeyError(f"unknown regression learner {learner!r}; known: {REGRESSION_LEARNERS}")
    y = y_train.astype(float).to_numpy()

    if learner in (CURATED_RIDGE, PBP_AUGMENTED_RIDGE, CROSS_SEASON_RIDGE, FULL_RIDGE):
        model = RidgeCV(alphas=RIDGE_ALPHA_GRID)
        model.fit(X_train, y, sample_weight=sample_weight)
        residuals = y - model.predict(X_train)
        return FittedRegressor(
            learner=learner,
            mu_test=np.asarray(model.predict(X_test), dtype=float),
            sigma=_dof_sigma(residuals, X_train.shape[1]),
            selected_columns=tuple(X_train.columns),
            details={"ridge_alpha": float(model.alpha_)},
            train_residuals=np.asarray(residuals, dtype=float),
        )

    if learner == LASSO_SELECT_RIDGE:
        # Per-fold L1 selection on the training rows only (no test leakage), then a
        # ridge refit on the surviving columns so coefficients are not L1-shrunk.
        selector = LassoCV(cv=5, random_state=42, max_iter=20000)
        selector.fit(X_train, y, sample_weight=sample_weight)
        nonzero = {
            column
            for column, coef in zip(X_train.columns, selector.coef_, strict=True)
            if abs(float(coef)) > 1e-9
        }
        keep = [c for c in X_train.columns if c in nonzero or c in always_keep]
        if not keep:
            keep = [c for c in X_train.columns if c in always_keep] or list(X_train.columns[:1])
        model = RidgeCV(alphas=RIDGE_ALPHA_GRID)
        model.fit(X_train[keep], y, sample_weight=sample_weight)
        residuals = y - model.predict(X_train[keep])
        return FittedRegressor(
            learner=learner,
            mu_test=np.asarray(model.predict(X_test[keep]), dtype=float),
            sigma=_dof_sigma(residuals, len(keep)),
            selected_columns=tuple(keep),
            details={
                "ridge_alpha": float(model.alpha_),
                "lasso_alpha": float(selector.alpha_),
                "selected_count": len(keep),
                "candidate_count": int(X_train.shape[1]),
            },
            train_residuals=np.asarray(residuals, dtype=float),
        )

    if learner == GBM_FULL:
        # Sigma uses inner out-of-fold residuals: in-sample boosted residuals
        # understate dispersion and would mis-price derived probabilities.
        model = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.05,
            max_iter=200,
            l2_regularization=1.0,
            min_samples_leaf=40,
            early_stopping=False,
            random_state=42,
        )
        oof = cross_val_predict(
            model,
            X_train,
            y,
            cv=KFold(n_splits=5, shuffle=True, random_state=42),
            params={"sample_weight": sample_weight},
        )
        residuals = y - np.asarray(oof, dtype=float)
        model.fit(X_train, y, sample_weight=sample_weight)
        sigma = float(math.sqrt(float((residuals**2).mean())))
        return FittedRegressor(
            learner=learner,
            mu_test=np.asarray(model.predict(X_test), dtype=float),
            sigma=sigma,
            selected_columns=tuple(X_train.columns),
            details={"sigma_method": "inner_5fold_oof"},
            train_residuals=np.asarray(residuals, dtype=float),
        )

    # ELASTIC_NET: L1/L2 blend for automatic feature selection with stability
    if learner == ELASTIC_NET:
        model = ElasticNetCV(
            cv=5,
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99],
            random_state=42,
            max_iter=20000,
        )
        model.fit(X_train, y, sample_weight=sample_weight)
        residuals = y - model.predict(X_train)
        return FittedRegressor(
            learner=learner,
            mu_test=np.asarray(model.predict(X_test), dtype=float),
            sigma=_dof_sigma(residuals, X_train.shape[1]),
            selected_columns=tuple(X_train.columns),
            details={
                "alpha": float(model.alpha_),
                "l1_ratio": float(model.l1_ratio_),
            },
            train_residuals=np.asarray(residuals, dtype=float),
        )

    raise ValueError(f"unhandled learner {learner!r}")
