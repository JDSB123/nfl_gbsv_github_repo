import gzip

from gbsv_nfl.models.segment_scores import (
    VARS,
    aggregate_segment_pbp,
    predict_segment_scores,
    team_features,
)

HDR = (
    "game_id,season,week,season_type,home_team,away_team,posteam,defteam,qtr,"
    "total_home_score,total_away_score,fixed_drive,fixed_drive_result,play_type,pass,epa,"
    "success,game_date\n"
)


def _csv(gid: str, date: str, home: str, away: str) -> str:
    rows = [
        f"{gid},2026,1,REG,{home},{away},{home},{away},1,0,0,1,Touchdown,pass,1,0.5,1,{date}",
        f"{gid},2026,1,REG,{home},{away},{home},{away},1,7,0,1,Touchdown,run,0,0.2,1,{date}",
        f"{gid},2026,1,REG,{home},{away},{away},{home},2,7,0,2,Punt,run,0,-0.4,0,{date}",
        f"{gid},2026,1,REG,{home},{away},{away},{home},2,7,3,3,Field goal,pass,1,0.1,1,{date}",
        f"{gid},2026,1,REG,{home},{away},{home},{away},4,14,3,4,Touchdown,pass,1,0.9,1,{date}",
    ]
    return "\n".join(rows) + "\n"


def test_aggregate_segment_scores_and_drives() -> None:
    payload = gzip.compress((HDR + _csv("g1", "2026-09-10", "GB", "CHI")).encode())
    rows = {r[2]: dict(zip(VARS, r[3:], strict=True)) for r in aggregate_segment_pbp(payload)}
    gb, chi = rows["GB"], rows["CHI"]
    assert (gb["q1_for"], gb["h1_for"], gb["fg_for"]) == (7, 7, 14)
    assert (chi["q1_for"], chi["h1_for"], chi["fg_for"]) == (0, 3, 3)
    assert gb["od_for"] == 7 and gb["od_ag"] == 0  # CHI had no Q1 drive
    assert gb["plays"] == 2 and gb["passr"] == 0.5 and chi["opp_plays"] == 2


def test_features_use_prior_games_only_and_predict() -> None:
    text = HDR + _csv("g1", "2026-09-10", "GB", "CHI") + _csv("g2", "2026-09-17", "CHI", "GB")
    rows = aggregate_segment_pbp(text.encode())
    assert team_features(rows, "2026-09-10") == {}
    early = team_features(rows, "2026-09-11")["GB"]
    assert early["fg_for"] == 14
    scores = predict_segment_scores(rows, "GB", "CHI", "2026-09-24")
    assert set(scores) == {"1h", "1q"}
    for h, a in scores.values():
        assert h >= 0 and a >= 0
    assert predict_segment_scores(rows, "GB", "KC", "2026-09-24") == {}
