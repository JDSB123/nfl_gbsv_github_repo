"""Fixed-split recent-form research; no production coefficients or market inputs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.pipeline.board_pricing import FG_SIGMA_MARGIN, phi

WINDOWS = (3, 5, 8)
SIDES = ("home", "away")
METRICS = ("points_for", "points_against", "off_epa", "def_epa", "off_sr", "def_sr")
FEATURES = tuple(
    f"form_{side}_{n}_{metric}" for n in WINDOWS for side in SIDES for metric in METRICS
)
BASE = ("served_margin", "served_total")
LABELS = ("home_score", "away_score")
RIDGE_ALPHA = 100.0
MIN_TRAIN_GAMES = 200
MIN_EVALUATION_GAMES = 50
TRAIN_END = 2022
TEST_SEASONS = (2023, 2024, 2025)
HOLDOUT_SEASON = 2026


def flatten_recent_form(form: dict[str, Any]) -> dict[str, float | None]:
    """Require complete games and both PBP directions, rather than filling missing with zero."""
    values: dict[str, float | None] = {}
    for n in WINDOWS:
        for side in SIDES:
            row = form["teams"][side]["windows"][str(n)]
            off, defense = row["offense"], row["defense_allowed"]
            complete = row["games"] == off["games"] == defense["games"] == n
            raw = (
                row["points_for_per_game"], row["points_against_per_game"],
                off["epa_per_play"], defense["epa_per_play"],
                off["success_rate"], defense["success_rate"],
            )
            for metric, value in zip(METRICS, raw, strict=True):
                values[f"form_{side}_{n}_{metric}"] = (
                    float(value) if complete and value is not None and math.isfinite(value)
                    else None
                )
    return values


def _metrics(
    margin: np.ndarray[Any, Any],
    total: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
) -> dict[str, float | int | None]:
    actual_m = labels[:, 0] - labels[:, 1]
    actual_t = labels[:, 0] + labels[:, 1]
    home, away = (total + margin) / 2, (total - margin) / 2
    p = np.array([phi(float(m) / FG_SIGMA_MARGIN) for m in margin])
    outcome = np.where(actual_m > 0, 1.0, np.where(actual_m < 0, 0.0, 0.5))
    decisive = actual_m != 0
    hits = np.where(margin == 0, 0.5, (margin > 0) == (actual_m > 0))
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    ece = 0.0
    for lo, hi in zip((0., .2, .4, .6, .8), (.2, .4, .6, .8, 1.0001), strict=True):
        mask = (p >= lo) & (p < hi)
        if mask.any():
            ece += float(mask.mean() * abs(p[mask].mean() - outcome[mask].mean()))
    return {
        "games": len(labels),
        "team_score_mae": float(
            (np.abs(home - labels[:, 0]).mean() + np.abs(away - labels[:, 1]).mean()) / 2
        ),
        "margin_mae": float(np.abs(margin - actual_m).mean()),
        "total_mae": float(np.abs(total - actual_t).mean()),
        "winner_pct": float(hits[decisive].mean()) if decisive.any() else None,
        "brier": float(np.mean((p - outcome) ** 2)),
        "log_loss": float(
            -np.mean(outcome * np.log(clipped) + (1 - outcome) * np.log(1 - clipped))
        ),
        "ece": ece,
    }


def evaluate_recent_form(frame: pd.DataFrame) -> dict[str, Any]:
    """One prespecified ridge residual fit through 2022, evaluated on 2023-25 and 2026.

    Both comparators use exactly the same games; no selection on test or holdout.
    Historical replay and the active baseline are not certified live predictions.
    """
    return evaluate_feature_residuals(
        frame, FEATURES, protocol="recent_form_fixed_split_v1",
        coverage_policy="both teams complete all 3/5/8-game windows and both PBP directions",
    )


def evaluate_feature_residuals(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    *,
    protocol: str,
    coverage_policy: str,
) -> dict[str, Any]:
    """Shared fixed-split experiment. Feature sets are specified before looking at results."""
    policy: dict[str, Any] = {
        "protocol": protocol,
        "promotion_eligible": False,
        "train_end": TRAIN_END,
        "test_seasons": list(TEST_SEASONS),
        "holdout_season": HOLDOUT_SEASON,
        "ridge_alpha": RIDGE_ALPHA,
        "min_train_games": MIN_TRAIN_GAMES,
        "min_evaluation_games": MIN_EVALUATION_GAMES,
        "coverage_policy": coverage_policy,
        "baseline": "pregame replay served projection; existing coefficients may be in-sample",
        "features": list(features),
    }
    required = ("game_id", "season", "mode", *BASE, *LABELS, *features)
    if not set(required) <= set(frame.columns):
        return {**policy, "status": "UNAVAILABLE", "reason": "missing replay columns"}
    rows = frame.loc[frame["mode"] == "pregame", list(required)].copy()
    if rows["game_id"].duplicated().any():
        raise ValueError("recent form replay contains duplicate game IDs")
    numbers = (*BASE, *LABELS, *features)
    vals = rows.loc[:, list(numbers)].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(vals.to_numpy(dtype=float)).all(axis=1)
    rows.loc[:, list(numbers)] = vals
    train_mask = rows["season"] <= TRAIN_END
    train = rows.loc[train_mask & valid]
    if len(train) < MIN_TRAIN_GAMES:
        return {**policy, "status": "INSUFFICIENT_TRAINING", "train_games": len(train)}
    x = train.loc[:, list(features)].to_numpy(dtype=float)
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = (x - mean) / sd
    actual = train.loc[:, list(LABELS)].to_numpy(dtype=float)
    target = np.column_stack((actual[:, 0] - actual[:, 1], actual.sum(axis=1)))
    residual = target - train.loc[:, list(BASE)].to_numpy(dtype=float)
    intercept = residual.mean(axis=0)
    weights = np.linalg.solve(
        z.T @ z + RIDGE_ALPHA * np.eye(z.shape[1]), z.T @ (residual - intercept)
    )
    comparisons: dict[str, Any] = {}
    for name, mask in (
        ("test_2023_2025", rows["season"].isin(TEST_SEASONS)),
        ("holdout_2026", rows["season"] == HOLDOUT_SEASON),
    ):
        cohort = rows.loc[mask & valid]
        n = len(cohort)
        detail: dict[str, Any] = {
            "eligible_games": n,
            "all_replay_games": int(mask.sum()),
            "status": "DESCRIPTIVE" if n >= MIN_EVALUATION_GAMES else "INSUFFICIENT",
        }
        if n:
            x_eval = cohort.loc[:, list(features)].to_numpy(dtype=float)
            baseline = cohort.loc[:, list(BASE)].to_numpy(dtype=float)
            labels = cohort.loc[:, list(LABELS)].to_numpy(dtype=float)
            candidate = baseline + intercept + ((x_eval - mean) / sd) @ weights
            detail["baseline"] = _metrics(baseline[:, 0], baseline[:, 1], labels)
            detail["candidate"] = _metrics(candidate[:, 0], candidate[:, 1], labels)
        comparisons[name] = detail
    return {
        **policy,
        "status": "SHADOW_EVALUATED",
        "train_games": len(train),
        "train_seasons": sorted(int(s) for s in train["season"].unique()),
        "fit": {
            "intercept": intercept.tolist(),
            "feature_mean": mean.tolist(),
            "feature_sd": sd.tolist(),
            "weights_margin_total": weights.tolist(),
        },
        "comparisons": comparisons,
    }
