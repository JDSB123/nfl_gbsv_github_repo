import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.features.situation import attach_situation, haversine_miles
from gbsv_nfl.providers.nflverse_injuries import InjuryReportRow, prior_week_out_counts


def test_haversine_sea_to_bos_is_about_2500_miles() -> None:
    miles = haversine_miles(47.6, -122.3, 42.3, -71.1)
    assert 2400 < miles < 2700


def test_travel_uses_prior_game_only() -> None:
    frame = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "season": 2025,
                "week": 1,
                "home_team_id": "SEA",
                "away_team_id": "NE",
                "latitude": 47.6,
                "longitude": -122.3,
                "timezone": "America/Los_Angeles",
                "roof": "outdoors",
                "is_neutral_site": False,
            },
            {
                "game_id": "g2",
                "season": 2025,
                "week": 2,
                "home_team_id": "NE",
                "away_team_id": "SEA",
                "latitude": 42.3,
                "longitude": -71.1,
                "timezone": "America/New_York",
                "roof": "outdoors",
                "is_neutral_site": False,
            },
        ]
    )
    out = attach_situation(frame)
    assert pd.isna(out.loc[0, "away_travel_miles"])
    assert out.loc[1, "away_travel_miles"] > 2400
    assert out.loc[1, "away_tz_shift_hours"] == 3.0
    assert out.loc[0, "outdoor"] == 1


def test_prior_week_injuries_ignore_current_week() -> None:
    rows = (
        InjuryReportRow(2025, 1, "SEA", "QB", "Out"),
        InjuryReportRow(2025, 1, "SEA", "WR", "Out"),
        InjuryReportRow(2025, 2, "SEA", "QB", "Out"),
    )
    skill, qb = prior_week_out_counts(rows, team_id="SEA", season=2025, week=2)
    assert skill == 2
    assert qb == 1
    assert prior_week_out_counts(rows, team_id="SEA", season=2025, week=1) == (None, None)
