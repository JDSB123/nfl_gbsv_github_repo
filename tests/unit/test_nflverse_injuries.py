from gbsv_nfl.providers.nflverse_injuries import (
    normalize_injuries_csv,
    prior_week_key_player_out_ids,
)


def test_injury_normalize_keeps_out_rows() -> None:
    csv_payload = b"""season,week,team,position,report_status
2024,1,SEA,QB,Out
2024,1,SEA,WR,Questionable
2024,1,NE,RB,Out
"""
    rows = normalize_injuries_csv(csv_payload, season=2024)
    assert len(rows) == 3
    assert {row.team_id for row in rows} == {"SEA", "NE"}


def test_injury_normalize_preserves_canonical_player_identity() -> None:
    csv_payload = b"""season,week,team,position,report_status,gsis_id,full_name
2025,1,SEA,QB,Out,00-0039999,Test Quarterback
2025,1,SEA,WR,Out,00-0038888,Test Receiver
2025,2,SEA,QB,Out,00-0037777,Current Week Player
"""
    rows = normalize_injuries_csv(csv_payload, season=2025)

    assert rows[0].provider_player_id == "00-0039999"
    assert rows[0].player_id is not None
    assert rows[1].player_id is not None
    assert rows[0].full_name == "Test Quarterback"
    prior_ids = prior_week_key_player_out_ids(
        rows,
        team_id="SEA",
        season=2025,
        week=2,
    )
    assert prior_ids == tuple(sorted((rows[0].player_id, rows[1].player_id)))
