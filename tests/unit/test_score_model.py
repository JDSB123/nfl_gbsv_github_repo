import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.models.score import KEEP_RULE, walk_forward_score_mae


def test_score_model_keep_rule_is_pre_registered() -> None:
    assert "UNAVAILABLE" in KEEP_RULE
    assert "No staking" in KEEP_RULE


def test_score_model_beats_league_mean_on_separated_teams() -> None:
    rows: list[dict[str, object]] = []
    for week in range(1, 6):
        rows.append(
            {
                "season": 2024,
                "week": week,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_score": 30,
                "away_score": 10,
            }
        )
        rows.append(
            {
                "season": 2024,
                "week": week,
                "home_team_id": "KC",
                "away_team_id": "CHI",
                "home_score": 27,
                "away_score": 13,
            }
        )
    for week in range(1, 4):
        rows.append(
            {
                "season": 2025,
                "week": week,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_score": 31,
                "away_score": 9,
            }
        )
    metrics = walk_forward_score_mae(pd.DataFrame(rows), 2025)
    assert metrics["n"] > 0
    assert metrics["keep_rule_passed"] is True
    assert metrics["staking_policy"] == "PASS"
    assert metrics["team_totals"] == "UNAVAILABLE"


def test_score_model_empty_frame_is_explicit() -> None:
    metrics = walk_forward_score_mae(pd.DataFrame(), 2025)
    assert metrics["n"] == 0
    assert metrics["keep_rule_passed"] is False
