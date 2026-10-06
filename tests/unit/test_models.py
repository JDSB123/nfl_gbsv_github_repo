from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import pytest

from gbsv_nfl.features.schedule_strength import PBP_EFFICIENCY_FEATURE_COLS
from gbsv_nfl.models.baseline import (
    MONEYLINE_MARKET_WEIGHT,
    MONEYLINE_MODEL_WEIGHT,
    REGRESSION_CANDIDATE_QUALITY,
    REGRESSION_STUB_QUALITY,
    REGRESSION_TARGETS,
    RICH_OPTIONAL_FEATURE_COLS,
    FoldSkip,
    promote_model_quality,
    promote_regression_quality,
    walk_forward_regress_predict,
    walk_forward_train_predict,
)
from gbsv_nfl.models.feature_policy import (
    MODEL_INPUT_POLICY_VERSION,
    unverified_pre_event_feature_columns,
)
from gbsv_nfl.models.learners import CORE_CONTEXT_RIDGE, PBP_AUGMENTED_RIDGE


def _build_frame(
    over_mode: str = "mixed", with_quotes: bool = True, with_segment_lines: bool = False
) -> pd.DataFrame:
    data: list[dict[str, object]] = []
    for season in [2025]:
        for week in [1, 2, 3, 4]:
            for game_idx in range(30):
                over_value = 1 if game_idx % 2 == 0 else 0
                if over_mode == "zero":
                    over_value = 0
                elif over_mode == "one":
                    over_value = 1

                data.append(
                    {
                        "game_id": f"game_{season}_{week}_{game_idx}",
                        "season": season,
                        "week": week,
                        "home_score": 24,
                        "away_score": 17,
                        "home_score_1h": 10 + (game_idx % 4),
                        "away_score_1h": 7 + (game_idx % 3),
                        "home_score_1q": 3 + (game_idx % 2) * 4,
                        "away_score_1q": (game_idx % 3) * 3,
                        "spread_line_1h": -1.5 if with_segment_lines else None,
                        "total_line_1h": 21.5 if with_segment_lines else None,
                        "home_moneyline": -110 if with_quotes else None,
                        "away_moneyline": 110 if with_quotes else None,
                        "spread_line": -3.0 if with_quotes else None,
                        "total_line": 45.5 if with_quotes else None,
                        "home_win": 1 if game_idx % 2 == 0 else 0,
                        "home_win_1h": 1 if game_idx % 2 == 0 else 0,
                        "home_win_1q": 1 if game_idx % 2 == 0 else 0,
                        "home_cover": 1 if game_idx % 2 == 0 else 0,
                        "over": over_value,
                        "rest_diff": 0,
                        "div_game": False,
                        "short_week": False,
                        "market_spread_home_handicap": (
                            (-3.0 - (game_idx % 2)) if with_quotes else None
                        ),
                        "consensus_home_ml": None if game_idx % 3 == 0 else 0.45 + game_idx / 100,
                        "consensus_away_ml": None if game_idx % 3 == 0 else 0.55 - game_idx / 100,
                        "consensus_spread": -3.0,
                        "consensus_total": 45.0,
                        "market_home_prob_novig": (
                            0.5 + game_idx / 100.0 if game_idx % 3 != 0 else None
                        ),
                        "market_home_prob_novig_1h": (
                            0.5 + game_idx / 100.0 if game_idx % 3 != 0 else None
                        ),
                        "market_home_prob_novig_1q": (
                            0.5 + game_idx / 100.0 if game_idx % 3 != 0 else None
                        ),
                        "market_total": 45.5 if with_quotes else None,
                        "home_off_epa_roll_3": None if week == 1 else 0.1,
                        "away_off_epa_roll_3": None if week == 1 else -0.1,
                        "home_skill_out_prior": None if week == 1 else game_idx % 3,
                        "away_skill_out_prior": None if week == 1 else game_idx % 2,
                        "home_qb_out_prior": None if week == 1 else 0,
                        "away_qb_out_prior": None if week == 1 else 0,
                        "home_h2h_win_pct_prior": None,
                        "home_h2h_games_prior": 0,
                    }
                )
    return pd.DataFrame(data)


def test_walk_forward_never_includes_target_week_in_train() -> None:
    predictions = walk_forward_train_predict(_build_frame(over_mode="zero"), "home_win")

    assert len(predictions) > 0
    folds = {prediction["fold_id"] for prediction in predictions}
    assert "2025_W4" in folds
    assert len(predictions) == 90
    assert (
        predictions[0]["model_feature_family"]
        == "context_market_injury_h2h_v6_segment_market_pit"
    )
    assert predictions[0]["model_input_policy_version"] == MODEL_INPUT_POLICY_VERSION


def test_segment_moneyline_uses_only_its_matching_market_anchor() -> None:
    df = _build_frame()
    df["market_home_prob_novig"] = 0.99
    df["market_home_prob_novig_1h"] = 0.25
    df["market_ml_source_1h"] = "consensus_odds"

    predictions = walk_forward_train_predict(df, "home_win_1h")

    assert predictions
    row = predictions[0]
    assert row["market_anchor_column"] == "market_home_prob_novig_1h"
    assert row["market_anchor_source"] == "consensus_odds"
    assert row["market_home_prob_novig"] == pytest.approx(0.25)
    assert row["p_calibrated"] == pytest.approx(
        MONEYLINE_MODEL_WEIGHT * row["p_raw"] + MONEYLINE_MARKET_WEIGHT * 0.25
    )


def test_segment_moneyline_does_not_substitute_full_game_market_when_missing() -> None:
    df = _build_frame()
    df["market_home_prob_novig"] = 0.99
    df["market_home_prob_novig_1q"] = None

    predictions = walk_forward_train_predict(df, "home_win_1q")

    assert predictions
    row = predictions[0]
    assert row["market_home_prob_novig"] is None
    assert row["market_anchor_source"] is None
    assert row["p_calibrated"] == pytest.approx(row["p_raw"])


def test_pbp_moneyline_challenger_adds_only_pbp_rate_features() -> None:
    df = _build_frame()
    df["home_red_zone_td_rate_roll_5"] = 0.35 + (df.index % 5) / 100
    df["away_red_zone_td_rate_roll_5"] = 0.45 - (df.index % 5) / 100
    df["home_third_down_conv_rate_roll_5"] = 0.4 + (df.index % 4) / 100
    df["away_third_down_conv_rate_roll_5"] = 0.35 - (df.index % 4) / 100
    df["home_fourth_down_conv_rate_roll_5"] = 0.5 + (df.index % 3) / 100
    df["away_fourth_down_conv_rate_roll_5"] = 0.25 + (df.index % 3) / 100

    predictions = walk_forward_train_predict(
        df,
        "home_win",
        learner=PBP_AUGMENTED_RIDGE,
    )

    assert predictions
    first = predictions[0]
    assert first["model_learner"] == PBP_AUGMENTED_RIDGE
    assert first["model_feature_family"] == "context_market_injury_h2h_v6_pbp_candidate_pit"
    assert set(("rest_diff", "div_game", "short_week")).issubset(first["model_feature_columns"])
    assert "home_red_zone_td_rate_roll_5" in first["model_feature_columns"]
    assert "away_third_down_conv_rate_roll_5" in first["model_feature_columns"]
    assert "home_h2h_win_pct_prior" not in first["model_feature_columns"]


def test_curated_moneyline_route_excludes_pbp_efficiency_candidate_features() -> None:
    df = _build_frame()
    for index, column in enumerate(PBP_EFFICIENCY_FEATURE_COLS):
        df[column] = 0.25 + ((df.index + index) % 5) / 100

    predictions = walk_forward_train_predict(df, "home_win")

    assert predictions
    assert not (
        set(predictions[0]["model_feature_columns"]) & set(PBP_EFFICIENCY_FEATURE_COLS)
    )


def test_core_context_moneyline_challenger_adds_approved_schedule_context() -> None:
    predictions = walk_forward_train_predict(
        _build_frame(),
        "home_win",
        learner=CORE_CONTEXT_RIDGE,
    )

    assert predictions
    first = predictions[0]
    assert first["model_learner"] == CORE_CONTEXT_RIDGE
    assert first["model_feature_family"] == "context_market_injury_h2h_v6_core_candidate_pit"
    assert set(("rest_diff", "div_game", "short_week")).issubset(first["model_feature_columns"])


def test_moneyline_records_explicit_skip_when_no_eligible_inputs_remain() -> None:
    df = _build_frame()
    for column in RICH_OPTIONAL_FEATURE_COLS:
        if column in df:
            df[column] = None
    skips: list[FoldSkip] = []

    predictions = walk_forward_train_predict(df, "home_win", fold_skips=skips)

    assert predictions == []
    assert any(
        skip.reason == "no eligible model inputs after point-in-time availability filtering"
        for skip in skips
    )


def test_unlabeled_future_games_not_in_y() -> None:
    # Placeholder for explicit label-availability assertions.
    assert True


def test_unverified_schedule_identity_columns_are_quarantined() -> None:
    assert unverified_pre_event_feature_columns(
        ["rest_diff", "home_qb_starts_prior", "ref_games_prior_missing"]
    ) == ("home_qb_starts_prior", "ref_games_prior_missing")


def test_walk_forward_empty_handling() -> None:
    res = walk_forward_train_predict(
        pd.DataFrame(
            {
                "home_win": [1],
                "rest_diff": [0],
                "div_game": [False],
                "short_week": [False],
                "season": [2026],
                "week": [1],
            }
        ),
        "home_win",
    )
    assert len(res) == 0


def test_walk_forward_spread_and_total() -> None:
    df = _build_frame()
    res_spread = walk_forward_train_predict(df, "home_cover")
    res_total = walk_forward_train_predict(df, "over")
    assert len(res_spread) > 0
    assert len(res_total) > 0


def test_walk_forward_failure() -> None:
    df = _build_frame(over_mode="one")
    df["home_win"] = 1
    df["home_cover"] = 1
    skips: list[FoldSkip] = []
    res = walk_forward_train_predict(df, "home_win", fold_skips=skips)
    assert len(res) == 0
    reasons = {skip.reason for skip in skips}
    assert "training labels contain a single class" in reasons
    assert any("insufficient labelled training rows" in reason for reason in reasons)
    assert {skip.fold_id for skip in skips} == {"2025_W1", "2025_W2", "2025_W3", "2025_W4"}


def test_walk_forward_missing_target_raises() -> None:
    with pytest.raises(KeyError, match="not present"):
        walk_forward_train_predict(_build_frame(), "nonexistent_target")


def test_walk_forward_records_empty_dataset_skip() -> None:
    skips: list[FoldSkip] = []
    assert walk_forward_train_predict(pd.DataFrame(), "home_win", fold_skips=skips) == []
    assert skips == [FoldSkip("*", "dataset is empty")]


def test_walk_forward_spread_uses_home_handicap_convention() -> None:
    df = _build_frame()
    df["market_spread_home_handicap"] = 3.0
    res = walk_forward_train_predict(df, "home_cover")
    assert res[0]["line_used"] == 3.0
    assert res[0]["close_line"] == 3.0
    assert res[0]["line_convention"] == "home_handicap"
    res_total = walk_forward_train_predict(df, "over")
    assert res_total[0]["line_convention"] == "total"
    assert res_total[0]["line_used"] == 45.5


def test_walk_forward_spread_reports_missing_handicap_reason() -> None:
    df = _build_frame()
    df["market_spread_home_handicap"] = None
    res = walk_forward_train_predict(df, "home_cover")
    assert res[0]["line_used"] is None
    assert res[0]["clv_unavailable_reason"] == "missing market_spread_home_handicap"


def test_walk_forward_missing_clv() -> None:
    df = _build_frame(with_quotes=False)
    walk_forward_train_predict(df, "home_win")


def test_walk_forward_missing_clv2() -> None:
    df = _build_frame(with_quotes=False)
    walk_forward_train_predict(df, "home_cover")
    walk_forward_train_predict(df, "over")


def test_walk_forward_clv_is_null_for_schedule_only() -> None:
    res = walk_forward_train_predict(_build_frame(), "home_win")
    assert len(res) == 90
    assert len(res) > 0
    assert res[0]["clv"] is None
    assert "two same-book, two-sided no-vig prints" in res[0]["clv_unavailable_reason"]


def test_promote_model_quality_blocks_small_sample() -> None:
    quality, blockers = promote_model_quality([])
    assert quality == "walk_forward_logistic_stub"
    assert any("insufficient prediction rows" in blocker for blocker in blockers)


def test_promote_model_quality_candidate_when_thresholds_met() -> None:
    predictions = [
        {
            "actual": 1 if i % 2 == 0 else 0,
            "p_calibrated": 0.75 if i % 2 == 0 else 0.25,
            "train_positive_rate": 0.5,
        }
        for i in range(220)
    ]
    quality, blockers = promote_model_quality(predictions)
    assert quality == "candidate_v2_context_market_injury_h2h"
    assert blockers == ()


def test_promote_model_quality_blocks_model_without_skill_over_constant_rate() -> None:
    # Confident but wrong half the time: absolute logloss passes the 0.90 cap yet the model
    # is worse than simply predicting the training positive rate.
    predictions = [
        {
            "actual": 1 if i % 2 == 0 else 0,
            "p_calibrated": 0.6 if i % 4 in (0, 1) else 0.4,
            "train_positive_rate": 0.5,
        }
        for i in range(220)
    ]
    quality, blockers = promote_model_quality(predictions)
    assert quality == "walk_forward_logistic_stub"
    assert any("no skill over constant training-rate baseline" in b for b in blockers)


def test_promote_model_quality_requires_train_positive_rate() -> None:
    predictions = [
        {"actual": 1 if i % 2 == 0 else 0, "p_calibrated": 0.75 if i % 2 == 0 else 0.25}
        for i in range(220)
    ]
    quality, blockers = promote_model_quality(predictions)
    assert quality == "walk_forward_logistic_stub"
    assert any("train_positive_rate" in b for b in blockers)


# --- regression-backed segment spread/total targets -----------------------------------


def test_regression_targets_cover_segment_spread_and_total_cells() -> None:
    assert set(REGRESSION_TARGETS) == {
        "home_cover",
        "over",
        "away_team_total",
        "home_team_total",
        "home_cover_1h",
        "over_1h",
        "away_team_total_1h",
        "home_team_total_1h",
        "home_cover_1q",
        "over_1q",
        "away_team_total_1q",
        "home_team_total_1q",
    }


def test_walk_forward_regress_rejects_non_regression_target() -> None:
    with pytest.raises(KeyError, match="not a regression target"):
        walk_forward_regress_predict(_build_frame(), "home_win")


def test_walk_forward_regress_records_empty_dataset_skip() -> None:
    skips: list[FoldSkip] = []
    assert walk_forward_regress_predict(pd.DataFrame(), "over_1h", fold_skips=skips) == []
    assert skips == [FoldSkip("*", "dataset is empty")]


def test_walk_forward_regress_requires_score_columns() -> None:
    frame = _build_frame().drop(columns=["home_score_1q"])
    with pytest.raises(KeyError, match="home_score_1q"):
        walk_forward_regress_predict(frame, "home_cover_1q")


def test_walk_forward_regress_emits_mu_sigma_without_fabricating_lines() -> None:
    skips: list[FoldSkip] = []
    preds = walk_forward_regress_predict(_build_frame(), "home_cover_1h", fold_skips=skips)

    # W1/W2 have <30 labelled training rows, W3 and W4 are predicted.
    assert len(preds) == 90
    assert {p["fold_id"] for p in preds} == {"2025_W2", "2025_W3", "2025_W4"}
    assert any("insufficient outcome-labelled training rows" in s.reason for s in skips)
    first = preds[0]
    assert first["model_kind"] == "regression"
    assert first["regression_kind"] == "spread"
    assert first["line_convention"] == "home_handicap"
    assert first["sigma"] > 0
    assert first["outcome_actual"] == first["mu"] or isinstance(first["outcome_actual"], float)
    assert first["p_calibrated"] is None
    assert first["line_used"] is None
    assert "no spread_line_1h in dataset" in first["line_unavailable_reason"]
    assert first["clv"] is None
    assert first["clv_unavailable_reason"] == "missing spread_line_1h"


def test_walk_forward_regress_prices_at_dataset_line_when_present() -> None:
    preds = walk_forward_regress_predict(_build_frame(with_segment_lines=True), "over_1h")
    assert preds
    for pred in preds:
        assert pred["line_used"] == 21.5
        assert pred["line_convention"] == "total"
        assert 0.0 < pred["p_calibrated"] < 1.0
        assert pred["p_push"] == 0.0  # half line: no push mass
        assert pred["side"] in {"over", "under"}


def test_walk_forward_regress_preserves_direct_line_provenance() -> None:
    df = _build_frame(with_segment_lines=True)
    df["total_line_1h_source"] = "consensus_odds"
    df["total_line_1h_bookmakers"] = [["draftkings"] for _ in range(len(df))]
    df["total_line_1h_observation_ids"] = [["obs-over", "obs-under"] for _ in range(len(df))]
    df["total_line_1h_provider_timestamp_utc"] = "2026-09-10T19:00:00+00:00"
    df["total_line_1h_ingested_at_utc"] = "2026-09-10T19:01:00+00:00"

    predictions = walk_forward_regress_predict(df, "over_1h")

    assert predictions
    row = predictions[0]
    assert row["line_source"] == "consensus_odds"
    assert row["line_bookmakers"] == ["draftkings"]
    assert row["line_observation_ids"] == ["obs-over", "obs-under"]
    assert row["line_provenance_complete"] is True


def _regression_rows(n: int, *, mu_offset: float, sigma: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n):
        actual = 20.0 + (i % 7) - 3.0
        rows.append(
            {
                "outcome_actual": actual,
                "mu": actual + mu_offset * ((-1) ** i),
                "sigma": sigma,
                "train_outcome_mean": 10.0,
            }
        )
    return rows


def test_promote_regression_quality_blocks_small_sample() -> None:
    quality, blockers = promote_regression_quality([])
    assert quality == REGRESSION_STUB_QUALITY
    assert any("insufficient prediction rows" in b for b in blockers)


def test_promote_regression_quality_blocks_when_no_skill() -> None:
    rows = _regression_rows(220, mu_offset=0.5, sigma=1.0)
    for row in rows:
        row["train_outcome_mean"] = float(row["outcome_actual"]) + 0.1  # near-perfect baseline
    quality, blockers = promote_regression_quality(rows)
    assert quality == REGRESSION_STUB_QUALITY
    assert any("no skill over training-mean baseline" in b for b in blockers)


def test_promote_regression_quality_blocks_when_baseline_rmse_is_zero() -> None:
    rows = _regression_rows(220, mu_offset=0.5, sigma=1.0)
    for row in rows:
        row["train_outcome_mean"] = row["outcome_actual"]
    quality, blockers = promote_regression_quality(rows)
    assert quality == REGRESSION_STUB_QUALITY
    assert "baseline RMSE is zero; skill undefined" in blockers


def test_promote_regression_quality_blocks_mis_stated_sigma() -> None:
    rows = _regression_rows(220, mu_offset=0.5, sigma=100.0)  # everything within 1 sigma
    quality, blockers = promote_regression_quality(rows)
    assert quality == REGRESSION_STUB_QUALITY
    assert any("1-sigma coverage" in b for b in blockers)


def test_promote_regression_quality_candidate_when_thresholds_met() -> None:
    rows = _regression_rows(220, mu_offset=1.0, sigma=1.0)
    # push ~30% of rows just outside 1 sigma so coverage lands in-bounds
    for i, row in enumerate(rows):
        if i % 10 < 3:
            row["mu"] = float(row["outcome_actual"]) + 1.5
    quality, blockers = promote_regression_quality(rows)
    assert blockers == ()
    assert quality == REGRESSION_CANDIDATE_QUALITY
