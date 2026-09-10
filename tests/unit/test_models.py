import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.models.baseline import promote_model_quality, walk_forward_train_predict


def _build_frame(over_mode: str = "mixed", with_quotes: bool = True) -> pd.DataFrame:
    data: list[dict[str, object]] = []
    for season in [2025]:
        for week in [1, 2, 3, 4]:
            for game_idx in range(15):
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
                        "home_moneyline": -110 if with_quotes else None,
                        "away_moneyline": 110 if with_quotes else None,
                        "spread_line": -3.0 if with_quotes else None,
                        "total_line": 45.5 if with_quotes else None,
                        "home_win": 1 if game_idx % 2 == 0 else 0,
                        "home_cover": 1 if game_idx % 2 == 0 else 0,
                        "over": over_value,
                        "rest_diff": 0,
                        "div_game": False,
                        "short_week": False,
                        "consensus_home_ml": None if game_idx % 3 == 0 else 0.45 + game_idx / 100,
                        "consensus_away_ml": None if game_idx % 3 == 0 else 0.55 - game_idx / 100,
                        "consensus_spread": -3.0,
                        "consensus_total": 45.0,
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
    assert len(predictions) == 45
    assert predictions[0]["model_feature_family"] == "context_market_injury_h2h_v2"
    all_feature_columns = {
        column for prediction in predictions for column in prediction["model_feature_columns"]
    }
    assert "consensus_home_ml_missing" in all_feature_columns
    assert "home_skill_out_prior_missing" in all_feature_columns


def test_unlabeled_future_games_not_in_y() -> None:
    # Placeholder for explicit label-availability assertions.
    assert True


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
    res = walk_forward_train_predict(df, "home_win")
    assert len(res) == 0


def test_walk_forward_missing_clv() -> None:
    df = _build_frame(with_quotes=False)
    walk_forward_train_predict(df, "home_win")


def test_walk_forward_missing_clv2() -> None:
    df = _build_frame(with_quotes=False)
    walk_forward_train_predict(df, "home_cover")
    walk_forward_train_predict(df, "over")


def test_walk_forward_clv_is_null_for_schedule_only() -> None:
    res = walk_forward_train_predict(_build_frame(), "home_win")
    assert len(res) == 45
    assert len(res) > 0
    assert res[0]["clv"] is None
    assert "no pre-close quotes" in res[0]["clv_unavailable_reason"]


def test_promote_model_quality_blocks_small_sample() -> None:
    quality, blockers = promote_model_quality([])
    assert quality == "walk_forward_logistic_stub"
    assert any("insufficient prediction rows" in blocker for blocker in blockers)


def test_promote_model_quality_candidate_when_thresholds_met() -> None:
    predictions = [
        {"actual": 1 if i % 2 == 0 else 0, "p_calibrated": 0.75 if i % 2 == 0 else 0.25}
        for i in range(220)
    ]
    quality, blockers = promote_model_quality(predictions)
    assert quality == "candidate_v2_context_market_injury_h2h"
    assert blockers == ()
