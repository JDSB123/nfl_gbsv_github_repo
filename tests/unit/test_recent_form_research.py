from typing import Any

import pandas as pd

from gbsv_nfl.models.recent_form_research import (
    FEATURES,
    evaluate_recent_form,
    flatten_recent_form,
)
from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.pipeline.recent_form import recent_team_form


def _frame() -> pd.DataFrame:
    rows = []
    for season, n in ((2021, 120), (2022, 120), (2023, 60), (2024, 60), (2025, 60), (2026, 60)):
        for i in range(n):
            signal = float(i % 7 - 3)
            row: dict[str, Any] = {
                "game_id": f"{season}-{i}", "season": season, "mode": "pregame",
                "served_margin": 0.0, "served_total": 44.0,
                "home_score": 22 + signal, "away_score": 22 - signal,
                **{f: 0.0 for f in FEATURES},
            }
            row[FEATURES[0]] = signal
            rows.append(row)
    return pd.DataFrame(rows)


def test_shadow_fit_never_learns_from_test_or_holdout_outcomes() -> None:
    frame = _frame()
    result = evaluate_recent_form(frame)
    assert result["status"] == "SHADOW_EVALUATED"
    assert result["train_seasons"] == [2021, 2022]
    assert result["promotion_eligible"] is False
    for name in ("test_2023_2025", "holdout_2026"):
        split = result["comparisons"][name]
        assert split["candidate"]["margin_mae"] < split["baseline"]["margin_mae"]
    changed = frame.copy()
    changed.loc[changed["season"] >= 2023, "home_score"] += 100
    assert evaluate_recent_form(changed)["fit"] == result["fit"]


def test_shadow_fit_does_not_impute_incomplete_form() -> None:
    frame = _frame()
    frame.loc[frame["season"] <= 2022, FEATURES[0]] = float("nan")
    result = evaluate_recent_form(frame)
    assert result["status"] == "INSUFFICIENT_TRAINING"
    assert result["train_games"] == 0


def test_flatten_incomplete_pbp_keeps_features_missing() -> None:
    past = GameRow("g1", 2026, 1, "LA", "BUF", 20, 10)
    target = GameRow("g2", 2026, 2, "LA", "BUF")
    form = recent_team_form([target], [past], [])["g2"]
    features = flatten_recent_form(form)
    assert set(features) == set(FEATURES)
    assert all(v is None for v in features.values())
