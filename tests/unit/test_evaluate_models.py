from unittest.mock import patch

from gbsv_nfl.models.baseline import evaluate_baseline


@patch('gbsv_nfl.models.baseline.build_dataset')
def test_evaluate_baseline_generates_metrics(mock_build, tmp_path):
    import pandas as pd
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
                    "over": 0,
                    "rest_diff": 0,
                    "div_game": False,
                    "short_week": False,
                })
    mock_build.return_value = pd.DataFrame(data)
    
    # Needs a mock directory path
    metrics = evaluate_baseline(tmp_path / "dummy.json", "ml", 2025)
    import os
    assert os.path.exists(tmp_path / "silver" / "models" / "ml" / "predictions_2025.parquet")
    
    # We should have metrics because walk_forward returns predictions
    assert metrics["n"] > 0
    assert metrics["logloss"] is not None
    assert metrics["brier"] is not None
    assert metrics["clv_mean"] is None

@patch('gbsv_nfl.models.baseline.build_dataset')
def test_evaluate_baseline_empty(mock_build, tmp_path):
    import pandas as pd
    mock_build.return_value = pd.DataFrame()
    metrics = evaluate_baseline(tmp_path / "dummy.json", "spread", 2025)
    assert metrics["n"] == 0
    assert metrics["logloss"] is None

@patch('gbsv_nfl.models.baseline.build_dataset')
def test_evaluate_baseline_target_coverage(mock_build, tmp_path):
    import pandas as pd
    mock_build.return_value = pd.DataFrame()
    metrics1 = evaluate_baseline(tmp_path / "dummy.json", "spread", 2025)
    metrics2 = evaluate_baseline(tmp_path / "dummy.json", "total", 2025)
    assert metrics1["n"] == 0
    assert metrics2["n"] == 0
