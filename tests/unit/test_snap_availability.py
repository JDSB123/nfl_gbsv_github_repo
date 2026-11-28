from dataclasses import dataclass

from gbsv_nfl.models.stats_ensemble import GameRow, predict
from gbsv_nfl.providers.nflverse_pbp_efficiency import QbGameEfficiency, TeamGameEfficiency
from gbsv_nfl.providers.nflverse_snap_counts import parse_snap_counts_csv, team_availability

CSV = (
    "game_id,season,game_type,week,player,position,team,offense_pct,defense_pct\n"
    "g1,2026,REG,1,Joe T-One,T,AAA,1.0,0\n"
    "g1,2026,REG,1,Wide Out,WR,AAA,0.8,0\n"
    "g2,2026,REG,2,Joe T-One,T,AAA,1.0,0\n"
    "g2,2026,REG,2,Wide Out,WR,AAA,NA,0\n"
    "g2,2026,REG,2,Corner,CB,AAA,0,0.9\n"
)


@dataclass(frozen=True)
class Inj:
    season: int
    week: int
    team_id: str
    full_name: str
    report_status: str


def test_parse_and_availability() -> None:
    snaps = parse_snap_counts_csv(CSV.encode())
    assert len(snaps) == 5
    assert {r.share for r in snaps if r.position == "CB"} == {0.9}
    inj = [Inj(2026, 3, "AAA", "Joe T-One", "Out"), Inj(2026, 3, "AAA", "Nobody", "Out")]
    impact, cont = team_availability(snaps, inj, team="AAA", season=2026, week=3)
    assert abs(impact - 0.6) < 1e-9  # Out x tackle weight x 1.0 share
    # avg shares: T 1.0, WR 0.4, CB 0.9; last week: T 1.0, WR 0.0, CB 0.9
    assert abs(cont - 1.9 / 2.3) < 1e-9
    assert team_availability(snaps, inj, team="ZZZ", season=2026, week=3) == (0.0, 1.0)
    # future reports are never used for earlier weeks
    assert team_availability(snaps, inj, team="AAA", season=2026, week=2)[0] == 0.0


def test_predict_applies_availability_only_with_pbp() -> None:
    hist, eff, qb = [], [], []
    for wk in range(1, 17):
        hist.append(GameRow(f"a{wk}", 2026, wk, "AAA", "BBB", 24, 21))
        hist.append(GameRow(f"b{wk}", 2026, wk, "CCC", "DDD", 17, 20))
        for o, d in (("AAA", "BBB"), ("BBB", "AAA"), ("CCC", "DDD"), ("DDD", "CCC")):
            eff.append(TeamGameEfficiency(2026, wk, o, d, 0.0, 0.45, 60))
        qb.append(QbGameEfficiency(2026, wk, "AAA", "A.Qb", 0.0, 35))
        qb.append(QbGameEfficiency(2026, wk, "BBB", "B.Qb", 0.0, 35))
    t = GameRow("t", 2026, 17, "AAA", "BBB")
    hurt = {("t", "AAA"): (3.0, 0.7), ("t", "BBB"): (0.0, 1.0)}
    p = predict([t], hist, sims=200, team_eff=eff, qb_eff=qb, availability=hurt)[0]
    q = predict([t], hist, sims=200, team_eff=eff, qb_eff=qb, availability={})[0]
    assert p["components"]["availability"]["injury_impact_diff"] == 3.0
    assert q["components"]["availability"] is None
    assert p["ensemble"]["home_margin"] < q["ensemble"]["home_margin"]
    base = predict([t], hist, sims=200, availability=hurt)[0]
    assert base["components"]["availability"] is None
