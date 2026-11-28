"""Coherent joint score-distribution model.

For each segment (FG / 1H / 1Q) one walk-forward fold fits TWO regressors — the home
team's points and the away team's points — and estimates the residual covariance between
them. Every market cell of that segment is then priced from that single bivariate normal:

- spread:          margin = home - away,  mu_h - mu_a,  var_h + var_a - 2*cov
- total:           total  = home + away,  mu_h + mu_a,  var_h + var_a + 2*cov
- home/away total: the marginal distributions
- moneyline:       P(margin > 0)

By construction the implied team totals sum to the implied game total and the spread,
total and moneyline cannot disagree with each other — unlike independent per-cell fits.
That guarantee applies only when all five persisted cells for a segment come from the same
joint invocation; per-cell production routing must not claim segment-level coherence.
Outputs use the same prediction-row schema as ``walk_forward_regress_predict`` /
``walk_forward_train_predict`` so the existing quality gates apply unchanged.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models.baseline import (
    CORE_FEATURE_COLS,
    MIN_REGRESSION_TRAIN_ROWS,
    MONEYLINE_MARKET_WEIGHT,
    MONEYLINE_MODEL_WEIGHT,
    PBP_AUGMENTED_REGRESSION_FEATURE_COLS,
    REGRESSION_FEATURE_COLS,
    REGRESSION_PROBABILITY_METHOD,
    REGRESSION_TARGETS,
    FoldSkip,
    _available_feature_columns,
    _prepare_feature_frames,
    moneyline_market_anchor_column,
    moneyline_market_anchor_source_column,
)
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.models.key_number_distribution import (
    spread_cover_probability,
    total_over_probability,
)
from gbsv_nfl.models.learners import (
    CURATED_RIDGE,
    FULL_FEATURE_LEARNERS,
    PBP_AUGMENTED_FEATURE_LEARNERS,
    PBP_AUGMENTED_RIDGE,
    fit_regressor,
)
from gbsv_nfl.models.normal_outcome import MIN_SIGMA


def _probability_at_line_with_key_numbers(
    kind: str, mu: float, sigma: float, line: float
) -> tuple[float, float]:
    """Probability calculation with NFL key number mass at 3 and 7.
    
    For spreads: uses key-number-aware distribution
    For totals: uses standard normal (key numbers don't apply to totals)
    """
    if kind == "spread":
        # Use key-number-aware spread probability
        # mu is predicted margin, line is the spread handicap
        p_cover, p_push = spread_cover_probability(mu, sigma, line)
        return (p_cover, p_push)
    else:
        # Totals don't have key numbers, use standard normal
        p_over, p_push = total_over_probability(mu, sigma, line)
        return (p_over, p_push)

JOINT_SCORE_MODEL_FAMILY = "joint_bivariate_normal_score_v3_segment_market_pit"
PBP_AUGMENTED_JOINT_SCORE_MODEL_FAMILY = "joint_bivariate_normal_score_v3_pbp_candidate_pit"

SEGMENT_SCORE_COLUMNS: dict[str, tuple[str, str]] = {
    "fg": ("home_score", "away_score"),
    "1h": ("home_score_1h", "away_score_1h"),
    "1q": ("home_score_1q", "away_score_1q"),
}


def segment_targets(segment: str) -> dict[str, str]:
    """Map cell role -> production target name for ``segment``."""
    if segment not in SEGMENT_SCORE_COLUMNS:
        raise ValueError(f"unknown segment {segment!r}; known: {sorted(SEGMENT_SCORE_COLUMNS)}")
    suffix = "" if segment == "fg" else f"_{segment}"
    return {
        "spread": f"home_cover{suffix}",
        "total": f"over{suffix}",
        "home_team_total": f"home_team_total{suffix}",
        "away_team_total": f"away_team_total{suffix}",
        "moneyline": f"home_win{suffix}",
    }


def _segment_line_columns(segment: str) -> list[str]:
    targets = segment_targets(segment)
    return [
        REGRESSION_TARGETS[t].line_column
        for role, t in targets.items()
        if role != "moneyline" and t in REGRESSION_TARGETS
    ]


def walk_forward_joint_score_predict(
    df: pd.DataFrame,
    segment: str,
    *,
    fold_skips: list[FoldSkip] | None = None,
    learner: str = CURATED_RIDGE,
) -> dict[str, list[dict[str, Any]]]:
    """Walk-forward joint home/away score model for one segment.

    Returns ``{target: predictions}`` for the segment's five cells.
    """
    if segment not in SEGMENT_SCORE_COLUMNS:
        raise KeyError(f"unknown segment {segment!r}; known: {sorted(SEGMENT_SCORE_COLUMNS)}")
    skips = fold_skips if fold_skips is not None else []
    targets = segment_targets(segment)
    out: dict[str, list[dict[str, Any]]] = {t: [] for t in targets.values()}
    if df.empty:
        skips.append(FoldSkip("*", "dataset is empty"))
        return out

    home_col, away_col = SEGMENT_SCORE_COLUMNS[segment]
    for column in (home_col, away_col):
        if column not in df.columns:
            raise KeyError(f"score column {column!r} is not present")
    df = df.copy()
    df["_home"] = pd.to_numeric(df[home_col], errors="coerce")
    df["_away"] = pd.to_numeric(df[away_col], errors="coerce")

    if learner in FULL_FEATURE_LEARNERS:
        feature_cols = _available_feature_columns(df)
    elif learner in PBP_AUGMENTED_FEATURE_LEARNERS:
        feature_cols = [c for c in PBP_AUGMENTED_REGRESSION_FEATURE_COLS if c in df]
    else:
        feature_cols = [c for c in REGRESSION_FEATURE_COLS if c in df]
    moneyline_anchor = moneyline_market_anchor_column(targets["moneyline"])
    if segment != "fg":
        feature_cols = [column for column in feature_cols if column != "market_home_prob_novig"]
    if moneyline_anchor in df.columns and moneyline_anchor not in feature_cols:
        feature_cols.append(moneyline_anchor)
    line_cols = [c for c in _segment_line_columns(segment) if c in df.columns]
    for c in line_cols:
        if c not in feature_cols:
            feature_cols.append(c)
    anchor_cols = tuple(
        c
        for c in (
            "market_spread_home_handicap",
            "market_total",
            moneyline_anchor,
            *line_cols,
        )
        if c in feature_cols
    )

    dropped_core = int(df[list(CORE_FEATURE_COLS)].isna().any(axis=1).sum())
    df = df.dropna(subset=list(CORE_FEATURE_COLS)).copy()
    if dropped_core:
        skips.append(FoldSkip("*", f"{dropped_core} rows dropped for missing core features"))
    if df.empty:
        skips.append(FoldSkip("*", "no rows remain after core-feature filter"))
        return out

    df = df.sort_values(["season", "week"])
    for _, window in df[["season", "week"]].drop_duplicates().iterrows():
        s, w = window["season"], window["week"]
        fold_id = f"{s}_W{w}"
        train_mask = (
            ((df["season"] < s) | ((df["season"] == s) & (df["week"] < w)))
            & df["_home"].notna()
            & df["_away"].notna()
        )
        test_mask = (df["season"] == s) & (df["week"] == w)
        train_df = df[train_mask]
        test_df = df[test_mask]
        if test_df.empty:
            skips.append(FoldSkip(fold_id, "no test rows"))
            continue
        if len(train_df) < MIN_REGRESSION_TRAIN_ROWS:
            skips.append(
                FoldSkip(
                    fold_id,
                    "insufficient outcome-labelled training rows: "
                    f"{len(train_df)} < {MIN_REGRESSION_TRAIN_ROWS}",
                )
            )
            continue

        X_train, X_test, model_cols = _prepare_feature_frames(train_df, test_df, feature_cols)
        weeks_ago = (s - train_df["season"]) * 18 + (w - train_df["week"])
        sample_weight = (0.85**weeks_ago).values
        y_home = train_df["_home"].astype(float)
        y_away = train_df["_away"].astype(float)

        fit_home = fit_regressor(
            learner, X_train, y_home, X_test, sample_weight=sample_weight, always_keep=anchor_cols
        )
        fit_away = fit_regressor(
            learner, X_train, y_away, X_test, sample_weight=sample_weight, always_keep=anchor_cols
        )
        sigma_h, sigma_a = fit_home.sigma, fit_away.sigma
        if not all(math.isfinite(v) and v > MIN_SIGMA for v in (sigma_h, sigma_a)):
            skips.append(FoldSkip(fold_id, "degenerate residual variance"))
            continue
        # Residual correlation between the two fitted score models on the training rows
        # (leakage-free: residuals are from the same fold's training set only).
        resid_h = fit_home.train_residuals
        resid_a = fit_away.train_residuals
        rho_raw = float(np.corrcoef(resid_h, resid_a)[0, 1]) if len(resid_h) > 2 else 0.0
        rho = rho_raw if math.isfinite(rho_raw) else 0.0
        cov = rho * sigma_h * sigma_a
        var_margin = sigma_h**2 + sigma_a**2 - 2.0 * cov
        var_total = sigma_h**2 + sigma_a**2 + 2.0 * cov
        if var_margin <= MIN_SIGMA**2 or var_total <= MIN_SIGMA**2:
            skips.append(FoldSkip(fold_id, "degenerate joint covariance"))
            continue
        sigma_margin = math.sqrt(var_margin)
        sigma_total = math.sqrt(var_total)
        train_means = {
            "home_team_total": float(y_home.mean()),
            "away_team_total": float(y_away.mean()),
            "spread": float((y_home - y_away).mean()),
            "total": float((y_home + y_away).mean()),
        }
        train_home_win_rate = float((y_home > y_away).mean())

        for i, (_, row) in enumerate(test_df.iterrows()):
            mu_h = float(fit_home.mu_test[i])
            mu_a = float(fit_away.mu_test[i])
            actual_h = row["_home"]
            actual_a = row["_away"]
            scored = pd.notna(actual_h) and pd.notna(actual_a)
            joint = {
                "mu_home": mu_h,
                "mu_away": mu_a,
                "sigma_home": sigma_h,
                "sigma_away": sigma_a,
                "rho": rho,
            }
            cells: dict[str, tuple[float, float, str]] = {
                "spread": (mu_h - mu_a, sigma_margin, "home_handicap"),
                "total": (mu_h + mu_a, sigma_total, "total"),
                "home_team_total": (mu_h, sigma_h, "team_total"),
                "away_team_total": (mu_a, sigma_a, "team_total"),
            }
            for role, (mu, sigma, convention) in cells.items():
                target = targets[role]
                spec = REGRESSION_TARGETS[target]
                line_value = row.get(spec.line_column)
                line = float(line_value) if pd.notna(line_value) else None
                if role == "spread":
                    outcome_actual = float(actual_h - actual_a) if scored else None
                elif role == "total":
                    outcome_actual = float(actual_h + actual_a) if scored else None
                elif role == "home_team_total":
                    outcome_actual = float(actual_h) if scored else None
                else:
                    outcome_actual = float(actual_a) if scored else None
                actual = row.get(target)
                pred: dict[str, Any] = {
                    "game_id": row["game_id"],
                    "target": target,
                    "fold_id": fold_id,
                    "model_kind": "regression",
                    "regression_kind": spec.kind,
                    "mu": mu,
                    "sigma": sigma,
                    "ridge_alpha": fit_home.details.get("ridge_alpha"),
                    "train_outcome_mean": train_means[role],
                    "train_row_count": len(train_df),
                    "outcome_actual": outcome_actual,
                    "actual": int(actual) if pd.notna(actual) else None,
                    "model_probability_method": REGRESSION_PROBABILITY_METHOD,
                    "model_feature_family": (
                        PBP_AUGMENTED_JOINT_SCORE_MODEL_FAMILY
                        if learner == PBP_AUGMENTED_RIDGE
                        else JOINT_SCORE_MODEL_FAMILY
                    ),
                    "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                    "model_learner": learner,
                    "model_feature_count": len(model_cols),
                    "model_feature_columns": model_cols,
                    "joint_score": joint,
                    "line_convention": convention,
                    "close_line": line,
                    "line_used": line,
                    "clv": None,
                    "clv_unavailable_reason": (
                        f"missing {spec.line_column}"
                        if line is None
                        else "no pre-close quotes; consensus close only"
                    ),
                }
                if line is None:
                    pred.update(
                        p_raw=None,
                        p_calibrated=None,
                        p_push=None,
                        side=None,
                        line_unavailable_reason=(
                            f"no {spec.line_column} in dataset; price at the quoted line downstream"
                        ),
                    )
                else:
                    # Use key-number-aware probability (spreads get mass at 3 & 7)
                    p_primary, p_push = _probability_at_line_with_key_numbers(
                        spec.kind, mu, sigma, line
                    )
                    pred["p_raw"] = p_primary
                    pred["p_calibrated"] = p_primary
                    pred["p_push"] = p_push
                    if spec.kind == "spread":
                        pred["side"] = "home" if p_primary > 0.5 else "away"
                    else:
                        pred["side"] = "over" if p_primary > 0.5 else "under"
                out[target].append(pred)

            # Moneyline from the same distribution: P(home margin > 0) with key numbers
            ml_target = targets["moneyline"]
            p_cover, _ = spread_cover_probability(mu_h - mu_a, sigma_margin, 0.0)
            p_model = p_cover
            market_value = row.get(moneyline_anchor)
            market_prob = float(market_value) if pd.notna(market_value) else None
            p_blend = (
                MONEYLINE_MODEL_WEIGHT * p_model + MONEYLINE_MARKET_WEIGHT * market_prob
                if market_prob is not None
                else p_model
            )
            ml_actual = row.get(ml_target)
            out[ml_target].append(
                {
                    "game_id": row["game_id"],
                    "target": ml_target,
                    "fold_id": fold_id,
                    "model_kind": "classification",
                    "p_raw": float(p_model),
                    "p_calibrated": float(p_blend),
                    "probability_method": (
                        "market_blended" if market_prob is not None else "model_from_score"
                    ),
                    "side": "home" if p_blend > 0.5 else "away",
                    "actual": int(ml_actual) if pd.notna(ml_actual) else None,
                    "train_positive_rate": train_home_win_rate,
                    "train_row_count": len(train_df),
                    "market_home_prob_novig": (market_prob),
                    "market_anchor_column": moneyline_anchor,
                    "market_anchor_source": (
                        str(row.get(moneyline_market_anchor_source_column(targets["moneyline"])))
                        if isinstance(
                            row.get(moneyline_market_anchor_source_column(targets["moneyline"])),
                            str,
                        )
                        else None
                    ),
                    "model_feature_family": JOINT_SCORE_MODEL_FAMILY,
                    "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                    "model_learner": learner,
                    "model_feature_count": len(model_cols),
                    "model_feature_columns": model_cols,
                    "joint_score": joint,
                    "line_used": None,
                    "close_line": None,
                    "clv": None,
                    "clv_unavailable_reason": (
                        "signed CLV requires two same-book, two-sided no-vig prints"
                    ),
                }
            )
    return out
