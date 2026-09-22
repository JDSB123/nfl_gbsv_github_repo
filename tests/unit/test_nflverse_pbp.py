from gbsv_nfl.providers.nflverse_pbp import normalize_pbp_csv


def test_period_scores_use_end_of_quarter_not_final() -> None:
    csv_payload = (
        b"game_id,season,week,qtr,play_id,total_home_score,"
        b"total_away_score,home_team,away_team,quarter_end\n"
        b"2024_01_NE_SEA,2024,1,1,10,0,0,SEA,NE,0\n"
        b"2024_01_NE_SEA,2024,1,1,40,7,3,SEA,NE,1\n"
        b"2024_01_NE_SEA,2024,1,2,80,10,3,SEA,NE,0\n"
        b"2024_01_NE_SEA,2024,1,2,120,13,10,SEA,NE,1\n"
        b"2024_01_NE_SEA,2024,1,4,400,27,13,SEA,NE,1\n"
    )
    records = normalize_pbp_csv(csv_payload, season=2024)
    assert len(records) == 1
    box = records[0]
    assert box.provider_game_id == "2024_01_NE_SEA"
    assert box.home_team_id == "SEA"
    assert box.away_team_id == "NE"
    assert box.home_score_1q == 7
    assert box.away_score_1q == 3
    assert box.home_score_1h == 13
    assert box.away_score_1h == 10
    assert (box.home_score_1h, box.away_score_1h) != (27, 13)


def test_missing_first_half_stays_null_and_is_not_filled_from_final() -> None:
    csv_payload = (
        b"game_id,season,week,qtr,play_id,total_home_score,"
        b"total_away_score,home_team,away_team\n"
        b"2024_02_DAL_PHI,2024,2,1,5,3,0,PHI,DAL\n"
        b"2024_02_DAL_PHI,2024,2,4,500,31,10,PHI,DAL\n"
    )
    records = normalize_pbp_csv(csv_payload, season=2024)
    assert len(records) == 1
    box = records[0]
    assert box.home_score_1q is None
    assert box.away_score_1q is None
    assert box.home_score_1h is None
    assert box.away_score_1h is None


def test_missing_pbp_columns_are_rejected() -> None:
    try:
        normalize_pbp_csv(b"game_id,season\n2024_01_NE_SEA,2024\n", season=2024)
    except ValueError as error:
        assert "missing columns" in str(error)
    else:
        raise AssertionError("expected schema error")


def test_other_seasons_are_ignored() -> None:
    csv_payload = (
        b"game_id,season,week,qtr,play_id,total_home_score,"
        b"total_away_score,home_team,away_team\n"
        b"2023_01_KC_DET,2023,1,2,90,14,7,DET,KC\n"
        b"2024_01_NE_SEA,2024,1,2,90,10,6,SEA,NE\n"
    )
    records = normalize_pbp_csv(csv_payload, season=2024)
    assert [item.provider_game_id for item in records] == ["2024_01_NE_SEA"]
    assert records[0].home_score_1h is None
    assert records[0].away_score_1h is None
