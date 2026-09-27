from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.models.baseline import evaluate_baseline


@patch("gbsv_nfl.models.baseline.build_dataset")
def test_evaluate_baseline_generates_metrics(mock_build: MagicMock, tmp_path: Path) -> None:
    data: list[dict[str, object]] = []
    for season in [2025]:
        for week in [1, 2, 3, 4]:
            for game_idx in range(30):
                data.append(
                    {
                        "game_id": f"game_{season}_{week}_{game_idx}",
                        "season": season,
                        "week": week,
                        "home_score": 24,
                        "away_score": 17,
                        "home_moneyline": -110,
                        "away_moneyline": 110,
                        "spread_line": -3.0,
                        "total_line": 45.5,
                        "home_win": 1 if game_idx % 2 == 0 else 0,
                        "home_cover": 1 if game_idx % 2 == 0 else 0,
                        "over": 0,
                        "rest_diff": 0,
                        "div_game": False,
                        "short_week": False,
                        "market_home_prob_novig": 0.5 + game_idx / 100.0,
                    }
                )

    mock_build.return_value = pd.DataFrame(data)
    metrics = evaluate_baseline(tmp_path / "dummy.json", "ml", 2025)

    output_dir = tmp_path / "silver" / "models" / "ml"
    assert (
        (output_dir / "predictions_2025.parquet").exists()
        or (output_dir / "predictions_2025.csv").exists()
    )
    assert metrics["n"] > 0
    assert metrics["logloss"] is not None
    assert metrics["brier"] is not None
    assert metrics["calibration_error"] is not None
    assert metrics["clv_mean"] is None


@patch("gbsv_nfl.models.baseline.build_dataset")
def test_evaluate_baseline_empty(mock_build: MagicMock, tmp_path: Path) -> None:
    mock_build.return_value = pd.DataFrame()
    metrics = evaluate_baseline(tmp_path / "dummy.json", "spread", 2025)
    assert metrics["n"] == 0
    assert metrics["logloss"] is None


@patch("gbsv_nfl.models.baseline.build_dataset")
def test_evaluate_baseline_target_coverage(mock_build: MagicMock, tmp_path: Path) -> None:
    mock_build.return_value = pd.DataFrame()
    metrics1 = evaluate_baseline(tmp_path / "dummy.json", "spread", 2025)
    metrics2 = evaluate_baseline(tmp_path / "dummy.json", "total", 2025)
    metrics3 = evaluate_baseline(tmp_path / "dummy.json", "1h_ml", 2025)
    metrics4 = evaluate_baseline(tmp_path / "dummy.json", "1q_ml", 2025)
    assert metrics1["n"] == 0
    assert metrics2["n"] == 0
    assert metrics3["n"] == 0
    assert metrics4["n"] == 0
