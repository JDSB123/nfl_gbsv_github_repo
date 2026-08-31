"""FG score-model v0. Keep rule is registered before metrics are read."""

from __future__ import annotations

from typing import Any

import pandas as pd  # type: ignore[import-untyped]

KEEP_RULE = (
    "Walk-forward 2025 MAE on home_score and away_score must be strictly lower "
    "than the league-mean baseline MAE on the same split. Team-total cells stay "
    "UNAVAILABLE. No staking. Do not label derived totals as sportsbook quotes."
)
SCORE_MODEL_VERSION = "score-v0.0.1"


def _league_means(train: pd.DataFrame) -> tuple[float, float]:
    home = train["home_score"].astype(float).mean()
    away = train["away_score"].astype(float).mean()
    return float(home), float(away)


def _team_means(train: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    scored: dict[str, list[float]] = {}
    allowed: dict[str, list[float]] = {}
    for row in train.itertuples(index=False):
        home_id = str(row.home_team_id)
        away_id = str(row.away_team_id)
        scored.setdefault(home_id, []).append(float(row.home_score))
        scored.setdefault(away_id, []).append(float(row.away_score))
        allowed.setdefault(home_id, []).append(float(row.away_score))
        allowed.setdefault(away_id, []).append(float(row.home_score))
    scored_mean = {team: sum(values) / len(values) for team, values in scored.items()}
    allowed_mean = {team: sum(values) / len(values) for team, values in allowed.items()}
    return scored_mean, allowed_mean


def walk_forward_score_mae(frame: pd.DataFrame, eval_season: int) -> dict[str, Any]:
    required = {"season", "week", "home_team_id", "away_team_id", "home_score", "away_score"}
    missing = required.difference(frame.columns)
    if missing:
        return {
            "n": 0,
            "keep_rule": KEEP_RULE,
            "keep_rule_passed": False,
            "reason": f"missing columns: {sorted(missing)}",
            "model_version": SCORE_MODEL_VERSION,
        }
    labeled = frame.dropna(
        subset=["home_score", "away_score", "home_team_id", "away_team_id"]
    ).copy()
    labeled = labeled.sort_values(["season", "week"])
    eval_rows = labeled[labeled["season"] == eval_season]
    if eval_rows.empty:
        return {
            "n": 0,
            "keep_rule": KEEP_RULE,
            "keep_rule_passed": False,
            "reason": f"no labeled {eval_season} rows",
            "model_version": SCORE_MODEL_VERSION,
        }

    model_abs: list[float] = []
    baseline_abs: list[float] = []
    n = 0
    weeks = sorted(int(week) for week in eval_rows["week"].unique())
    for week in weeks:
        train = labeled[(labeled["season"] < eval_season) | (labeled["week"] < week)]
        test = eval_rows[eval_rows["week"] == week]
        if train.empty or test.empty:
            continue
        league_home, league_away = _league_means(train)
        scored_mean, allowed_mean = _team_means(train)
        for row in test.itertuples(index=False):
            home_id = str(row.home_team_id)
            away_id = str(row.away_team_id)
            pred_home = 0.5 * scored_mean.get(home_id, league_home) + 0.5 * allowed_mean.get(
                away_id, league_away
            )
            pred_away = 0.5 * scored_mean.get(away_id, league_away) + 0.5 * allowed_mean.get(
                home_id, league_home
            )
            model_abs.append(abs(pred_home - float(row.home_score)))
            model_abs.append(abs(pred_away - float(row.away_score)))
            baseline_abs.append(abs(league_home - float(row.home_score)))
            baseline_abs.append(abs(league_away - float(row.away_score)))
            n += 1
    if n == 0:
        return {
            "n": 0,
            "keep_rule": KEEP_RULE,
            "keep_rule_passed": False,
            "reason": "no walk-forward fold with prior games",
            "model_version": SCORE_MODEL_VERSION,
        }
    model_mae = sum(model_abs) / len(model_abs)
    baseline_mae = sum(baseline_abs) / len(baseline_abs)
    passed = model_mae < baseline_mae
    return {
        "n": n,
        "model_mae": model_mae,
        "league_mean_mae": baseline_mae,
        "keep_rule": KEEP_RULE,
        "keep_rule_passed": passed,
        "model_version": SCORE_MODEL_VERSION,
        "decision": "KEEP_FOR_RESEARCH" if passed else "REJECT",
        "staking_policy": "PASS",
        "team_totals": "UNAVAILABLE",
    }
