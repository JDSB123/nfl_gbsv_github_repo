import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from gbsv_nfl.models.bakeoff import (
    ALL_TARGETS,
    PRODUCTION_VARIANT,
    _hit_rate_vs_line,
    _verdict,
    load_feature_frame,
    render_table,
    run_bakeoff,
    write_bakeoff,
)
from gbsv_nfl.models.baseline import MONEYLINE_MARKET_WEIGHT, MONEYLINE_MODEL_WEIGHT
from gbsv_nfl.models.feature_policy import (
    MODEL_INPUT_POLICY_VERSION,
    UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS,
)
from gbsv_nfl.models.learners import (
    CORE_CONTEXT_RIDGE,
    CURATED_RIDGE,
    FULL_RIDGE,
    GBM_FULL,
    LASSO_SELECT_RIDGE,
    PBP_AUGMENTED_RIDGE,
    REGRESSION_LEARNERS,
    fit_regressor,
)
from gbsv_nfl.models.score_distribution import (
    JOINT_SCORE_MODEL_FAMILY,
    segment_targets,
    walk_forward_joint_score_predict,
)


def _build_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for week in (1, 2, 3, 4):
        for i in range(30):
            rows.append(
                {
                    "game_id": f"g_{week}_{i}",
                    "season": 2025,
                    "week": week,
                    "home_score": 24,
                    "away_score": 17,
                    "home_score_1h": 10 + (i % 4),
                    "away_score_1h": 7 + (i % 3),
                    "home_score_1q": 3 + (i % 2) * 4,
                    "away_score_1q": (i % 3) * 3,
                    "spread_line_1h": None,
                    "total_line_1h": None,
                    "home_moneyline": -110,
                    "away_moneyline": 110,
                    "spread_line": -3.0,
                    "total_line": 45.5,
                    "home_win": 1 if i % 2 == 0 else 0,
                    "home_cover": 1 if i % 2 == 0 else 0,
                    "over": 1 if i % 2 == 0 else 0,
                    "rest_diff": 0,
                    "div_game": False,
                    "short_week": False,
                    "market_spread_home_handicap": -3.0 - (i % 2),
                    "consensus_home_ml": None if i % 3 == 0 else 0.45 + i / 100,
                    "consensus_away_ml": None if i % 3 == 0 else 0.55 - i / 100,
                    "consensus_spread": -3.0,
                    "consensus_total": 45.0,
                    "market_home_prob_novig": 0.5 + i / 100.0 if i % 3 != 0 else None,
                    "market_home_prob_novig_1h": 0.5 + i / 100.0 if i % 3 != 0 else None,
                    "market_home_prob_novig_1q": 0.5 + i / 100.0 if i % 3 != 0 else None,
                    "home_off_epa_roll_3": None if week == 1 else 0.1,
                    "away_off_epa_roll_3": None if week == 1 else -0.1,
                    "home_skill_out_prior": None if week == 1 else i % 3,
                    "away_skill_out_prior": None if week == 1 else i % 2,
                    "home_qb_out_prior": None if week == 1 else 0,
                    "away_qb_out_prior": None if week == 1 else 0,
                    "home_h2h_win_pct_prior": None,
                    "home_h2h_games_prior": 0,
                }
            )
    return pd.DataFrame(rows)


def _xy(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = pd.Series(2.0 * X["f0"] - X["f1"] + rng.normal(scale=0.5, size=n))
    return X.iloc[:-20], y.iloc[:-20], X.iloc[-20:]


@pytest.mark.parametrize("learner", REGRESSION_LEARNERS)
def test_fit_regressor_returns_sigma_and_predictions(learner: str) -> None:
    X_train, y_train, X_test = _xy()
    fitted = fit_regressor(learner, X_train, y_train, X_test, sample_weight=np.ones(len(X_train)))
    assert fitted.learner == learner
    assert len(fitted.mu_test) == len(X_test)
    assert fitted.sigma > 0
    assert len(fitted.train_residuals) == len(X_train)
    assert set(fitted.selected_columns) <= set(X_train.columns)


def test_lasso_keeps_anchor_columns() -> None:
    X_train, y_train, X_test = _xy()
    fitted = fit_regressor(
        LASSO_SELECT_RIDGE,
        X_train,
        y_train,
        X_test,
        sample_weight=np.ones(len(X_train)),
        always_keep=("f5",),
    )
    assert "f5" in fitted.selected_columns
    assert "f0" in fitted.selected_columns


def test_fit_regressor_rejects_unknown_learner() -> None:
    X_train, y_train, X_test = _xy()
    with pytest.raises((ValueError, KeyError)):
        fit_regressor("nope", X_train, y_train, X_test, sample_weight=np.ones(len(X_train)))


def test_walk_forward_regress_accepts_learners() -> None:
    from gbsv_nfl.models.baseline import walk_forward_regress_predict

    df = _noisy_frame()
    for learner in (LASSO_SELECT_RIDGE,):
        preds = walk_forward_regress_predict(df, "home_cover", learner=learner)
        assert preds
        assert preds[0]["model_learner"] == learner


def test_segment_targets_cover_five_cells() -> None:
    assert len(segment_targets("fg")) == 5
    assert set(segment_targets("1h").values()) == {
        "home_cover_1h",
        "over_1h",
        "home_team_total_1h",
        "away_team_total_1h",
        "home_win_1h",
    }
    with pytest.raises(ValueError):
        segment_targets("2h")


def _noisy_frame() -> pd.DataFrame:
    df = _build_frame()
    rng = np.random.default_rng(1)
    for col in ("home_score", "away_score"):
        df[col] = df[col] + rng.integers(-10, 11, size=len(df))
    return df


def test_joint_score_model_prices_all_cells_coherently() -> None:
    df = _noisy_frame()
    by_target = walk_forward_joint_score_predict(df, "fg", learner=CURATED_RIDGE)
    assert set(by_target) == set(segment_targets("fg").values())
    first = by_target["home_cover"][0]
    assert first["model_feature_family"] == JOINT_SCORE_MODEL_FAMILY
    js = first["joint_score"]
    assert js["sigma_home"] > 0 and js["sigma_away"] > 0 and -1 <= js["rho"] <= 1
    total = by_target["over"][0]
    assert total["mu"] == pytest.approx(js["mu_home"] + js["mu_away"])
    ml = by_target["home_win"][0]
    assert 0.0 < ml["p_calibrated"] < 1.0


def test_joint_segment_moneyline_uses_matching_market_anchor() -> None:
    df = _noisy_frame()
    df["market_home_prob_novig"] = 0.99
    df["market_home_prob_novig_1q"] = 0.25
    df["market_ml_source_1q"] = "consensus_odds"

    by_target = walk_forward_joint_score_predict(df, "1q", learner=CURATED_RIDGE)

    row = by_target["home_win_1q"][0]
    assert row["market_anchor_column"] == "market_home_prob_novig_1q"
    assert row["market_anchor_source"] == "consensus_odds"
    assert row["market_home_prob_novig"] == pytest.approx(0.25)
    assert row["p_calibrated"] == pytest.approx(
        MONEYLINE_MODEL_WEIGHT * row["p_raw"] + MONEYLINE_MARKET_WEIGHT * 0.25
    )


def test_full_joint_model_excludes_unverified_schedule_identity_features() -> None:
    df = _noisy_frame()
    for index, column in enumerate(UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS):
        df[column] = index + (df.index % 3)

    by_target = walk_forward_joint_score_predict(df, "1q", learner=FULL_RIDGE)

    model_columns = {
        column
        for predictions in by_target.values()
        for column in predictions[0]["model_feature_columns"]
    }
    assert not model_columns.intersection(UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS)


def test_hit_rate_vs_line() -> None:
    rows: list[dict[str, Any]] = [
        {"side": "home", "line_used": -3.0, "outcome_actual": 7, "regression_kind": "spread"},
        {"side": "away", "line_used": -3.0, "outcome_actual": 7, "regression_kind": "spread"},
        {"side": "over", "line_used": 44.5, "outcome_actual": 50, "regression_kind": "total"},
        {"side": "over", "line_used": 44.0, "outcome_actual": 44, "regression_kind": "total"},
        {"side": None, "line_used": 44.0, "outcome_actual": 44, "regression_kind": "total"},
    ]
    rate, n = _hit_rate_vs_line(rows)
    assert n == 3
    assert rate == pytest.approx(2 / 3)
    assert _hit_rate_vs_line([]) == (None, 0)


def test_verdict_prefers_production_on_ties_and_blockers() -> None:
    prod = {"quality_blockers": [], "metrics": {"skill_vs_training_mean": 0.05}}
    tie = {"quality_blockers": [], "metrics": {"skill_vs_training_mean": 0.05}}
    blocked = {"quality_blockers": ["x"], "metrics": {"skill_vs_training_mean": 0.9}}
    better = {"quality_blockers": [], "metrics": {"skill_vs_training_mean": 0.06}}
    v = _verdict("over", {PRODUCTION_VARIANT: prod, "a": tie, "b": blocked})
    assert v["recommended_variant"] == PRODUCTION_VARIANT and not v["changed"]
    v = _verdict("over", {PRODUCTION_VARIANT: prod, "a": better})
    assert v["recommended_variant"] == "a" and v["changed"]


def test_run_bakeoff_end_to_end(tmp_path: Path) -> None:
    df = _noisy_frame()
    payload = run_bakeoff(
        df,
        learners=(CURATED_RIDGE,),
        include_joint=True,
        targets=("home_cover", "home_win"),
        max_workers=1,
    )
    assert payload["production_variant"] == PRODUCTION_VARIANT
    assert payload["model_input_policy_version"] == MODEL_INPUT_POLICY_VERSION
    assert PRODUCTION_VARIANT in payload["targets"]["home_cover"]
    assert f"joint:{CURATED_RIDGE}" in payload["targets"]["home_win"]
    assert set(payload["verdicts"]) == {"home_cover", "home_win"}
    out = tmp_path / "bakeoff.json"
    write_bakeoff(payload, out)
    assert out.exists()
    table = render_table(payload)
    assert "home_cover" in table
    assert len(ALL_TARGETS) == 15


def test_bakeoff_routes_pbp_challenger_for_regression_and_moneyline() -> None:
    df = _noisy_frame()
    for column, value in {
        "home_red_zone_td_rate_roll_5": 0.5,
        "away_red_zone_td_rate_roll_5": 0.4,
        "home_third_down_conv_rate_roll_5": 0.45,
        "away_third_down_conv_rate_roll_5": 0.35,
        "home_fourth_down_conv_rate_roll_5": 0.5,
        "away_fourth_down_conv_rate_roll_5": 0.25,
    }.items():
        df[column] = value + (df.index % 3) / 100

    payload = run_bakeoff(
        df,
        learners=(CURATED_RIDGE, CORE_CONTEXT_RIDGE, PBP_AUGMENTED_RIDGE),
        include_joint=False,
        targets=("home_cover", "home_win"),
        max_workers=1,
    )

    assert f"independent:{PBP_AUGMENTED_RIDGE}" in payload["targets"]["home_cover"]
    assert f"independent:{PBP_AUGMENTED_RIDGE}" in payload["targets"]["home_win"]
    assert f"independent:{CORE_CONTEXT_RIDGE}" not in payload["targets"]["home_cover"]
    assert f"independent:{CORE_CONTEXT_RIDGE}" in payload["targets"]["home_win"]


def test_load_feature_frame_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_feature_frame(tmp_path)


def test_production_variants_hold_all_cells_to_current_policy_baseline() -> None:
    from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS

    assert set(PRODUCTION_VARIANTS) == set(ALL_TARGETS)
    assert set(PRODUCTION_VARIANTS.values()) == {PRODUCTION_VARIANT}


def test_predict_target_with_variant_routes_families() -> None:
    from gbsv_nfl.models.bakeoff import predict_target_with_variant

    df = _noisy_frame()
    prod = predict_target_with_variant(df, "home_cover", fold_skips=[])
    assert prod and prod[0]["model_learner"] == CURATED_RIDGE
    joint = predict_target_with_variant(
        df, "over", fold_skips=[], variants={"over": f"joint:{CURATED_RIDGE}"}
    )
    assert joint and joint[0]["model_feature_family"] == JOINT_SCORE_MODEL_FAMILY
    ml = predict_target_with_variant(df, "home_win", fold_skips=[])
    assert ml
    pbp = predict_target_with_variant(
        df,
        "home_win",
        fold_skips=[],
        variants={"home_win": f"independent:{PBP_AUGMENTED_RIDGE}"},
    )
    assert pbp and pbp[0]["model_learner"] == PBP_AUGMENTED_RIDGE
    core = predict_target_with_variant(
        df,
        "home_win",
        fold_skips=[],
        variants={"home_win": f"independent:{CORE_CONTEXT_RIDGE}"},
    )
    assert core and core[0]["model_learner"] == CORE_CONTEXT_RIDGE
    with pytest.raises(ValueError):
        predict_target_with_variant(df, "home_win", fold_skips=[], variants={"home_win": "x:y"})
    with pytest.raises(ValueError):
        predict_target_with_variant(
            df, "home_win", fold_skips=[], variants={"home_win": f"independent:{GBM_FULL}"}
        )


def test_bakeoff_worker_helpers_in_process() -> None:
    import gbsv_nfl.models.bakeoff as bk

    df = _noisy_frame()

    assert bk._resolve_workers(None, 1) == 1
    assert bk._resolve_workers(4, 1) == 1
    assert bk._resolve_workers(1, 10) == 1
    assert bk._resolve_workers(100, 3) == 3
    assert bk._resolve_workers(None, 2) >= 1

    bk._limit_worker_threads()
    assert os.environ["OMP_NUM_THREADS"] == "1"

    bk._WORKER_FRAME = None
    with pytest.raises(RuntimeError):
        bk._worker_frame()
    bk._init_worker(df)
    assert bk._worker_frame() is df

    bk._WORKER_TARGETS = frozenset({"home_win"})
    assert bk._worker_targets() == frozenset({"home_win"})

    indep = bk._indep_entry((CURATED_RIDGE, "home_cover"))
    assert indep is not None and indep[0] == "home_cover"
    assert bk._indep_entry((GBM_FULL, "home_win")) is None

    joint = bk._joint_entry((CURATED_RIDGE, "fg"))
    assert isinstance(joint, list)

    results: dict[str, dict[str, Any]] = {"home_cover": {}}
    bk._store_cell(results, ("home_cover", "v", {"ok": 1}))
    bk._store_cell(results, ("unknown", "v", {"ok": 1}))
    assert results["home_cover"]["v"] == {"ok": 1}
    assert "unknown" not in results

    bk._log_progress(1, 2, f"independent:{CURATED_RIDGE}", "home_cover")
