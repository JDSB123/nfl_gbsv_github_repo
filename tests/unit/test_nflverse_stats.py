from gbsv_nfl.providers.nflverse_stats import normalize_team_week_csv


def test_team_week_epa_is_offense_plus_opponent_offense_allowed() -> None:
    csv_payload = b"""season,week,team,opponent_team,game_id,passing_epa,rushing_epa,passing_cpoe
2024,1,SEA,NE,2024_01_NE_SEA,0.4,0.1,2.5
2024,1,NE,SEA,2024_01_NE_SEA,-0.2,0.0,-1.0
"""
    records = normalize_team_week_csv(csv_payload, season=2024)
    by_team = {record.team_id: record for record in records}
    assert by_team["SEA"].off_epa == 0.5
    assert by_team["SEA"].def_epa == -0.2
    assert by_team["SEA"].passing_cpoe == 2.5
    assert by_team["NE"].off_epa == -0.2
    assert by_team["NE"].def_epa == 0.5
    assert by_team["NE"].passing_cpoe == -1.0


def test_missing_epa_columns_are_rejected() -> None:
    try:
        normalize_team_week_csv(b"season,week,team\n2024,1,SEA\n", season=2024)
    except ValueError as error:
        assert "missing columns" in str(error)
    else:
        raise AssertionError("expected schema error")


def test_split_epa_and_turnovers_populated_from_opponent() -> None:
    csv_payload = (
        b"season,week,team,opponent_team,game_id,passing_epa,rushing_epa,passing_cpoe,"
        b"passing_interceptions,fumbles_lost_total\n"
        b"2024,1,SEA,NE,2024_01_NE_SEA,0.4,0.1,2.5,1,1\n"
        b"2024,1,NE,SEA,2024_01_NE_SEA,-0.2,0.3,-1.0,2,0\n"
    )
    records = normalize_team_week_csv(csv_payload, season=2024)
    by_team = {record.team_id: record for record in records}

    sea = by_team["SEA"]
    assert sea.off_passing_epa == 0.4
    assert sea.off_rushing_epa == 0.1
    # Defensive mirror comes from the opponent's offensive row (NE).
    assert sea.def_passing_epa == -0.2
    assert sea.def_rushing_epa == 0.3
    # SEA gave the ball away once (INT) + once (fumble lost) = 2; takeaways mirror NE giveaways.
    assert sea.giveaways == 2.0
    assert sea.takeaways == 2.0

    ne = by_team["NE"]
    assert ne.giveaways == 2.0
    assert ne.takeaways == 2.0

