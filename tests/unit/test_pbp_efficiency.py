import gzip

from gbsv_nfl.models.stats_ensemble import GameRow, predict
from gbsv_nfl.providers.nflverse_pbp_efficiency import (
    QbGameEfficiency,
    TeamGameEfficiency,
    aggregate_pbp_csv,
)

CSV = (
    "game_id,season,week,posteam,defteam,play_type,epa,success,passer_player_name,qb_epa,qb_dropback\n"
    "g,2026,1,AAA,BBB,pass,0.5,1,A.Qb,0.5,1\n"
    "g,2026,1,AAA,BBB,run,-0.1,0,NA,NA,0\n"
    "g,2026,1,BBB,AAA,pass,-0.4,0,B.Qb,-0.4,1\n"
    "g,2026,1,BBB,AAA,no_play,NA,NA,NA,NA,0\n"
)


def test_aggregate_pbp_csv() -> None:
    teams, qbs = aggregate_pbp_csv(gzip.compress(CSV.encode()))
    by = {(t.offense, t.defense): t for t in teams}
    assert by[("AAA", "BBB")].plays == 2
    assert abs(by[("AAA", "BBB")].epa_mean - 0.2) < 1e-9
    assert {q.passer: q.dropbacks for q in qbs} == {"A.Qb": 1, "B.Qb": 1}


def test_predict_uses_pbp_when_available() -> None:
    hist, eff, qb = [], [], []
    for wk in range(1, 17):
        hist.append(GameRow(f"a{wk}", 2026, wk, "AAA", "BBB", 30, 10))
        hist.append(GameRow(f"b{wk}", 2026, wk, "CCC", "DDD", 17, 20))
        for o, d, e in (
            ("AAA", "BBB", 0.2),
            ("BBB", "AAA", -0.2),
            ("CCC", "DDD", 0.0),
            ("DDD", "CCC", 0.0),
        ):
            eff.append(TeamGameEfficiency(2026, wk, o, d, e, 0.5 + e / 2, 60))
        qb.append(QbGameEfficiency(2026, wk, "AAA", "A.Qb", 6.0, 35))
        qb.append(QbGameEfficiency(2026, wk, "BBB", "B.Qb", -6.0, 35))
    target = GameRow("t", 2026, 17, "AAA", "BBB")
    p = predict([target], hist, sims=500, team_eff=eff, qb_eff=qb)[0]
    assert p["components"]["pbp_efficiency"]["qb_epa_per_dropback_diff"] > 0
    assert p["market_inputs_used"] is False
    base = predict([target], hist, sims=500)[0]
    assert base["components"]["pbp_efficiency"] is None
