import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.features.schedule_strength import (
    attach_context_diffs,
    attach_prior_margins,
    attach_prior_pbp_efficiency,
    attach_prior_segment_scoring,
    expected_calibration_error,
)


def _four_week_frame() -> pd.DataFrame:
    # SEA: W1 +7, W2 +3, W3 -2, W4 +40 (current must not leak into the roll)
    return pd.DataFrame(
        [
            {
                "game_id": "g1",
                "season": 2025,
                "week": 1,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_score": 24,
                "away_score": 17,
            },
            {
                "game_id": "g2",
                "season": 2025,
                "week": 2,
                "home_team_id": "SEA",
                "away_team_id": "ARI",
                "home_score": 20,
                "away_score": 17,
            },
            {
                "game_id": "g3",
                "season": 2025,
                "week": 3,
                "home_team_id": "LAR",
                "away_team_id": "SEA",
                "home_score": 27,
                "away_score": 25,
            },
            {
                "game_id": "g4",
                "season": 2025,
                "week": 4,
                "home_team_id": "SEA",
                "away_team_id": "SF",
                "home_score": 50,
                "away_score": 10,
            },
        ]
    )


def test_rolling_margin_requires_full_window_and_excludes_current_week() -> None:
    frame = attach_prior_margins(_four_week_frame(), window=3)
    week4 = frame.loc[frame["week"] == 4].iloc[0]
    assert week4["home_margin_roll_5"] == (7 + 3 + -2) / 3
    assert pd.isna(frame.loc[frame["week"] == 1, "home_margin_roll_5"].iloc[0])
    assert pd.isna(frame.loc[frame["week"] == 2, "home_margin_roll_5"].iloc[0])


def test_rolling_margin_does_not_impute_zero_when_short() -> None:
    history = attach_prior_margins(_four_week_frame(), window=5)
    week4 = history.loc[history["week"] == 4].iloc[0]
    assert pd.isna(week4["home_margin_roll_5"])


def test_attach_prior_margins_is_noop_without_team_ids() -> None:
    frame = pd.DataFrame({"season": [2025], "week": [1], "home_score": [24], "away_score": [17]})
    out = attach_prior_margins(frame)
    assert "home_margin_roll_5" not in out.columns


def test_expected_calibration_error_perfectly_calibrated() -> None:
    y_true = pd.Series([0, 0, 1, 1])
    y_prob = pd.Series([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y_true, y_prob, n_bins=2) == 0.0


def _segment_frame() -> pd.DataFrame:
    # SEA 1Q points for: W1=7, W2=3, W3=0 (as away), current W4 must not leak.
    return pd.DataFrame(
        [
            {
                "game_id": "g1",
                "season": 2025,
                "week": 1,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_score_1q": 7,
                "away_score_1q": 0,
                "home_score_1h": 14,
                "away_score_1h": 3,
            },
            {
                "game_id": "g2",
                "season": 2025,
                "week": 2,
                "home_team_id": "SEA",
                "away_team_id": "ARI",
                "home_score_1q": 3,
                "away_score_1q": 7,
                "home_score_1h": 10,
                "away_score_1h": 10,
            },
            {
                "game_id": "g3",
                "season": 2025,
                "week": 3,
                "home_team_id": "LAR",
                "away_team_id": "SEA",
                "home_score_1q": 10,
                "away_score_1q": 0,
                "home_score_1h": 20,
                "away_score_1h": 6,
            },
            {
                "game_id": "g4",
                "season": 2025,
                "week": 4,
                "home_team_id": "SEA",
                "away_team_id": "SF",
                "home_score_1q": 21,
                "away_score_1q": 0,
                "home_score_1h": 35,
                "away_score_1h": 0,
            },
        ]
    )


def test_segment_scoring_rolls_prior_games_and_excludes_current() -> None:
    frame = attach_prior_segment_scoring(_segment_frame(), window=3)
    week4 = frame.loc[frame["week"] == 4].iloc[0]
    # SEA 1Q points for over prior three games: 7 (W1) + 3 (W2) + 0 (W3 away) = 10/3.
    assert week4["home_seg_1q_pf_roll_5"] == (7 + 3 + 0) / 3
    # The 21-point current-week explosion must not leak in.
    assert week4["home_seg_1q_pf_roll_5"] != 21
    # Insufficient prior history returns null, never zero.
    assert pd.isna(frame.loc[frame["week"] == 1, "home_seg_1q_pf_roll_5"].iloc[0])


def test_segment_scoring_noop_without_period_columns() -> None:
    frame = pd.DataFrame(
        {
            "game_id": ["g1"],
            "season": [2025],
            "week": [1],
            "home_team_id": ["SEA"],
            "away_team_id": ["NE"],
        }
    )
    out = attach_prior_segment_scoring(frame)
    assert out["home_seg_1q_pf_roll_5"].isna().all()


def _pbp_efficiency_frame() -> pd.DataFrame:
    rows: list[dict[str, int | str]] = []
    home_touchdowns = [1, 1, 1, 1, 2, 100]
    away_touchdowns = [0, 0, 0, 0, 1, 100]
    home_fourth_conversions = [0, 1, 0, 1, 0, 100]
    for week in range(1, 7):
        rows.append(
            {
                "game_id": f"g{week}",
                "season": 2025,
                "week": week,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "home_red_zone_opportunities": 2 if week < 6 else 100,
                "away_red_zone_opportunities": 2 if week < 6 else 100,
                "home_red_zone_touchdowns": home_touchdowns[week - 1],
                "away_red_zone_touchdowns": away_touchdowns[week - 1],
                "home_third_down_attempts": 4 if week < 6 else 100,
                "away_third_down_attempts": 4 if week < 6 else 100,
                "home_third_down_conversions": 2 if week < 6 else 100,
                "away_third_down_conversions": 1 if week < 6 else 100,
                "home_fourth_down_attempts": 1 if week < 6 else 100,
                "away_fourth_down_attempts": 1 if week < 6 else 100,
                "home_fourth_down_conversions": home_fourth_conversions[week - 1],
                "away_fourth_down_conversions": 0 if week < 6 else 100,
            }
        )
    return pd.DataFrame(rows)


def test_pbp_efficiency_rates_pool_prior_games_and_exclude_current_week() -> None:
    out = attach_prior_pbp_efficiency(_pbp_efficiency_frame(), window=5)
    week6 = out.loc[out["week"] == 6].iloc[0]

    # Prior SEA offensive red-zone rate: (1 + 1 + 1 + 1 + 2) / (5 * 2) = 0.6.
    assert week6["home_red_zone_td_rate_roll_5"] == 0.6
    # SEA defensive rate is the away offence's prior red-zone rate: 1 / 10.
    assert week6["home_red_zone_td_rate_allowed_roll_5"] == 0.1
    assert week6["home_third_down_conv_rate_roll_5"] == 0.5
    assert week6["home_third_down_conv_rate_allowed_roll_5"] == 0.25
    assert week6["home_fourth_down_conv_rate_roll_5"] == 0.4
    # Week 6's deliberately impossible 100/100 values must never enter its feature row.
    assert week6["home_red_zone_td_rate_roll_5"] != 1.0
    assert pd.isna(out.loc[out["week"] == 5, "home_red_zone_td_rate_roll_5"].iloc[0])


def test_pbp_efficiency_stays_missing_without_count_primitives() -> None:
    frame = pd.DataFrame(
        {
            "game_id": ["g1"],
            "season": [2025],
            "week": [1],
            "home_team_id": ["SEA"],
            "away_team_id": ["NE"],
        }
    )
    out = attach_prior_pbp_efficiency(frame)
    assert out["home_red_zone_td_rate_roll_5"].isna().all()
    assert out["away_fourth_down_conv_rate_allowed_roll_5"].isna().all()



def test_expected_calibration_error_empty() -> None:
    assert expected_calibration_error(pd.Series(dtype=float), pd.Series(dtype=float)) is None


def test_context_diffs_are_home_minus_away_and_keep_nulls() -> None:
    frame = pd.DataFrame(
        {
            "home_off_epa_roll_5": [0.4, None],
            "home_def_epa_roll_5": [0.1, 0.1],
            "away_off_epa_roll_5": [0.2, 0.2],
            "away_def_epa_roll_5": [0.0, 0.0],
            "home_cpoe_roll_5": [2.0, 2.0],
            "away_cpoe_roll_5": [1.0, None],
            "home_margin_roll_5": [3.0, 3.0],
            "away_margin_roll_5": [1.0, 1.0],
        }
    )
    out = attach_context_diffs(frame)
    assert round(float(out.loc[0, "epa_net_diff_5"]), 10) == 0.1
    assert pd.isna(out.loc[1, "epa_net_diff_5"])
    assert out.loc[0, "cpoe_diff_5"] == 1.0
    assert pd.isna(out.loc[1, "cpoe_diff_5"])
    assert out.loc[0, "margin_diff_5"] == 2.0
