import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.features.situation import _tz_shift, attach_situation, haversine_miles
from gbsv_nfl.providers.nflverse_injuries import (
    InjuryReportRow,
    prior_week_out_counts,
    prior_week_position_out_count,
)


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
                "kickoff_utc": "2025-09-07T20:00:00+00:00",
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
                "kickoff_utc": "2025-09-14T20:00:00+00:00",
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


def test_timezone_shift_uses_iana_dst_rules() -> None:
    # Denver observes daylight time in September while Phoenix does not.
    assert _tz_shift(
        {"tz": "America/Phoenix"},
        "America/Denver",
        "2025-09-14T20:00:00+00:00",
    ) == 1.0
    assert _tz_shift(
        {"tz": "Europe/Paris"},
        "America/New_York",
        "2025-10-12T17:00:00+00:00",
    ) == -6.0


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


def test_prior_week_position_out_count_uses_latest_prior_week_only() -> None:
    rows = (
        InjuryReportRow(2025, 1, "SEA", "WR", "Out"),
        InjuryReportRow(2025, 1, "SEA", "WR", "Out"),
        InjuryReportRow(2025, 2, "SEA", "WR", "Out"),
        InjuryReportRow(2025, 2, "SEA", "RB", "Out"),
    )
    assert prior_week_position_out_count(
        rows,
        team_id="SEA",
        season=2025,
        week=2,
        position="WR",
    ) == 2
    assert prior_week_position_out_count(
        rows,
        team_id="SEA",
        season=2025,
        week=3,
        position="WR",
    ) == 1
