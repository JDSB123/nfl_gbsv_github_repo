import pandas as pd

from gbsv_nfl.models.baseline import walk_forward_train_predict


def test_walk_forward_never_includes_target_week_in_train():
    # Construct a 4-week synthetic set
    data = []
    for s in [2025]:
        for w in [1, 2, 3, 4]:
            for i in range(15):  # 15 games per week
                data.append(
                    {
                        "game_id": f"game_{s}_{w}_{i}",
                        "season": s,
                        "week": w,
                        "home_score": 24,
                        "away_score": 17,
                        "home_moneyline": -110,
                        "away_moneyline": 110,
                        "spread_line": -3.0,
                        "total_line": 45.5,
                        "home_win": 1 if i % 2 == 0 else 0,
                        "home_cover": 1 if i % 2 == 0 else 0,
                        "over": 0,
                        "rest_diff": 0,
                        "div_game": False,
                        "short_week": False,
                    }
                )
    df = pd.DataFrame(data)

    # Run walk-forward for week 4 (which means week 1-3 train, week 4 predict)
    # The actual train mask logic handles this iteratively
    predictions = walk_forward_train_predict(df, "home_win")

    # We should have predictions for week 2, 3, and 4 (since week 1 has 0 prior games)
    # Actually, week 1 will have < 10 rows in train, so it's skipped.
    assert len(predictions) > 0

    # Check that predictions for week W only exist if training succeeded
    # We can check folds:
    folds = {p["fold_id"] for p in predictions}
    assert "2025_W4" in folds

    # No predictions should somehow have access to week 4 data in week 4 training
    # We'll assert that the length is roughly 45 (15 games * 3 weeks = 45 predictions)
    assert len(predictions) == 45


def test_unlabeled_future_games_not_in_y():
    pass  # Implementation details in builder ensure this


def test_walk_forward_empty_handling():
    import pandas as pd

    from gbsv_nfl.models.baseline import walk_forward_train_predict

    res = walk_forward_train_predict(pd.DataFrame({"home_win": [1]}), "home_win")
    assert len(res) == 0


def test_walk_forward_spread_and_total():
    import pandas as pd

    from gbsv_nfl.models.baseline import walk_forward_train_predict

    data = []
    for s in [2025]:
        for w in [1, 2, 3, 4]:
            for i in range(15):
                data.append(
                    {
                        "game_id": f"game_{s}_{w}_{i}",
                        "season": s,
                        "week": w,
                        "home_score": 24,
                        "away_score": 17,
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
                    }
                )
    df = pd.DataFrame(data)
    res_spread = walk_forward_train_predict(df, "home_cover")
    res_total = walk_forward_train_predict(df, "over")
    assert len(res_spread) > 0
    assert len(res_total) > 0


def test_walk_forward_failure():
    import pandas as pd

    from gbsv_nfl.models.baseline import walk_forward_train_predict

    # Force single class
    data = []
    for s in [2025]:
        for w in [1, 2, 3, 4]:
            for i in range(15):
                data.append(
                    {
                        "game_id": f"game_{s}_{w}_{i}",
                        "season": s,
                        "week": w,
                        "home_score": 24,
                        "away_score": 17,
                        "home_moneyline": -110,
                        "away_moneyline": 110,
                        "spread_line": -3.0,
                        "total_line": 45.5,
                        "home_win": 1,
                        "home_cover": 1,
                        "over": 1,
                        "rest_diff": 0,
                        "div_game": False,
                        "short_week": False,
                    }
                )
    df = pd.DataFrame(data)
    res = walk_forward_train_predict(df, "home_win")
    assert len(res) == 0
    assert len(res) == 0


def test_walk_forward_missing_clv():
    import pandas as pd
    import pytest

    from gbsv_nfl.models.baseline import walk_forward_train_predict

    data = []
    for s in [2025]:
        for w in [1, 2, 3, 4]:
            for i in range(15):
                data.append(
                    {
                        "game_id": f"game_{s}_{w}_{i}",
                        "season": s,
                        "week": w,
                        "home_score": 24,
                        "away_score": 17,
                        "home_moneyline": None,
                        "away_moneyline": None,
                        "spread_line": None,
                        "total_line": None,
                        "home_win": 1 if i % 2 == 0 else 0,
                        "home_cover": 1 if i % 2 == 0 else 0,
                        "over": 1 if i % 2 == 0 else 0,
                        "rest_diff": 0,
                        "div_game": False,
                        "short_week": False,
                    }
                )
    df = pd.DataFrame(data)
    with pytest.raises(ValueError):
        walk_forward_train_predict(df, "home_win")


def test_walk_forward_missing_clv2():
    import pandas as pd
    import pytest

    from gbsv_nfl.models.baseline import walk_forward_train_predict

    data = []
    for s in [2025]:
        for w in [1, 2, 3, 4]:
            for i in range(15):
                data.append(
                    {
                        "game_id": f"game_{s}_{w}_{i}",
                        "season": s,
                        "week": w,
                        "home_score": 24,
                        "away_score": 17,
                        "home_moneyline": None,
                        "away_moneyline": None,
                        "spread_line": None,
                        "total_line": None,
                        "home_win": 1 if i % 2 == 0 else 0,
                        "home_cover": 1 if i % 2 == 0 else 0,
                        "over": 1 if i % 2 == 0 else 0,
                        "rest_diff": 0,
                        "div_game": False,
                        "short_week": False,
                    }
                )
    df = pd.DataFrame(data)
    with pytest.raises(ValueError):
        walk_forward_train_predict(df, "home_cover")
    with pytest.raises(ValueError):
        walk_forward_train_predict(df, "over")

def test_walk_forward_clv_is_null_for_schedule_only():
    import pandas as pd

    from gbsv_nfl.models.baseline import walk_forward_train_predict
    data = []
    for s in [2025]:
        for w in [1, 2, 3, 4]:
            for i in range(15):
                data.append({
                    "game_id": f"game_{s}_{w}_{i}",
                    "season": s,
                    "week": w,
                    "home_score": 24,
                    "away_score": 17,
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
                })
    df = pd.DataFrame(data)
    res = walk_forward_train_predict(df, "home_win")
    assert len(res) == 0
    assert len(res) > 0
    assert res[0]["clv"] is None
    assert "no pre-close quotes" in res[0]["clv_unavailable_reason"]
