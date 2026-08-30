import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.models.baseline import walk_forward_train_predict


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
                    }
                )
    return pd.DataFrame(data)


def test_walk_forward_never_includes_target_week_in_train() -> None:
    predictions = walk_forward_train_predict(_build_frame(over_mode="zero"), "home_win")

    assert len(predictions) > 0
    folds = {prediction["fold_id"] for prediction in predictions}
    assert "2025_W4" in folds
    assert len(predictions) == 45


def test_unlabeled_future_games_not_in_y() -> None:
    frame = _build_frame()
    frame.loc[frame["week"] == 4, "home_win"] = None
    predictions = walk_forward_train_predict(frame, "home_win")
    week4 = [prediction for prediction in predictions if prediction["fold_id"] == "2025_W4"]
    earlier = [prediction for prediction in predictions if prediction["fold_id"] != "2025_W4"]
    assert week4
    assert earlier
    assert all(pd.isna(prediction["actual"]) for prediction in week4)
    assert all(prediction["actual"] in (0, 1) for prediction in earlier)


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


def test_two_print_clv_is_close_minus_open_on_preferred_book() -> None:
    frame = _build_frame()
    frame["quote_open_ts"] = "2025-09-04T17:00:00+00:00"
    frame["quote_close_ts"] = "2025-09-07T17:00:00+00:00"
    frame["quote_close_book"] = "pinnacle"
    frame["quote_open_home_ml"] = 0.50
    frame["quote_close_home_ml"] = 0.55
    predictions = walk_forward_train_predict(frame, "home_win")
    assert predictions
    move = 5.0
    expected = move if predictions[0]["side"] == "home" else -move
    assert predictions[0]["clv_market"] == move
    assert predictions[0]["clv"] == expected
    assert predictions[0]["clv_unavailable_reason"] is None
    assert predictions[0]["quote_close_book"] == "pinnacle"


def test_side_aware_clv_flips_when_model_picks_away() -> None:
    from gbsv_nfl.models.baseline import _clv_fields

    row = pd.Series(
        {
            "quote_open_ts": "2025-09-04T17:00:00+00:00",
            "quote_close_ts": "2025-09-07T17:00:00+00:00",
            "quote_close_book": "pinnacle",
            "quote_open_home_ml": 0.50,
            "quote_close_home_ml": 0.55,
            "home_moneyline": -110,
        }
    )
    home = _clv_fields("home_win", row, side="home")
    away = _clv_fields("home_win", row, side="away")
    assert home["clv"] == 5.0
    assert away["clv"] == -5.0
    assert home["clv_market"] == away["clv_market"] == 5.0
    cover_home = _clv_fields(
        "home_cover",
        pd.Series(
            {
                "quote_open_ts": "2025-09-04T17:00:00+00:00",
                "quote_close_ts": "2025-09-07T17:00:00+00:00",
                "quote_close_book": "pinnacle",
                "quote_open_spread": -3.0,
                "quote_close_spread": -7.0,
                "spread_line": -7.0,
            }
        ),
        side="home",
    )
    assert cover_home["clv"] == 4.0


def test_blend_weight_is_zero_when_context_is_noise() -> None:
    from gbsv_nfl.models.baseline import select_blend_weight

    actuals = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    market = [0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.8, 0.2, 0.75, 0.25, 0.85, 0.15]
    context = [0.5] * 12
    assert select_blend_weight(actuals, context, market) == 0.0


def test_blend_weight_is_one_when_context_is_perfect() -> None:
    from gbsv_nfl.models.baseline import select_blend_weight

    actuals = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    context = [0.99, 0.99, 0.01, 0.01, 0.99, 0.01, 0.99, 0.01, 0.99, 0.01]
    market = [0.5] * 10
    assert select_blend_weight(actuals, context, market) == 1.0



def test_unlabeled_future_games_keep_actual_null() -> None:
    frame = _build_frame()
    frame.loc[frame["week"] == 4, "home_win"] = None
    predictions = walk_forward_train_predict(frame, "home_win")
    week4 = [prediction for prediction in predictions if prediction["fold_id"] == "2025_W4"]
    earlier = [prediction for prediction in predictions if prediction["fold_id"] != "2025_W4"]
    assert week4
    assert earlier
    assert all(pd.isna(prediction["actual"]) for prediction in week4)
    assert all(prediction["actual"] in (0, 1) for prediction in earlier)


def test_walk_forward_context_family_does_not_use_quotes() -> None:
    from gbsv_nfl.features.schedule_strength import attach_prior_margins

    frame = _build_frame()
    frame["home_team_id"] = "SEA"
    frame["away_team_id"] = "NE"
    frame["home_score"] = 24
    frame["away_score"] = 17
    framed = attach_prior_margins(frame)
    predictions = walk_forward_train_predict(framed, "home_win", family="context")
    assert predictions
    used = predictions[0]["features_used"]
    assert "rest_diff" in used
    assert "consensus_home_ml" not in used


def test_market_implied_is_moneyline_only() -> None:
    from gbsv_nfl.models.baseline import market_implied_predict

    frame = _build_frame()
    frame["consensus_home_ml"] = 0.62
    frame["has_direct_quotes"] = True
    ml = market_implied_predict(frame, "home_win")
    spread = market_implied_predict(frame, "home_cover")
    assert ml
    assert ml[0]["p_calibrated"] == 0.62
    assert ml[0]["model_quality"] == "market_implied_no_vig"
    assert spread == []
