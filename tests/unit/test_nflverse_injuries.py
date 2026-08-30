from gbsv_nfl.providers.nflverse_injuries import normalize_injuries_csv


def test_injury_normalize_keeps_out_rows() -> None:
    csv_payload = b"""season,week,team,position,report_status
2024,1,SEA,QB,Out
2024,1,SEA,WR,Questionable
2024,1,NE,RB,Out
"""
    rows = normalize_injuries_csv(csv_payload, season=2024)
    assert len(rows) == 3
    assert {row.team_id for row in rows} == {"SEA", "NE"}
