# ruff: noqa
"""Point-in-time roster-departure features for the qb/injury residual refit (2026-11-19).

Run after ``stats_improvement_20261021/live_residual_bt.py`` (which writes ``rawfeats.pkl``
with the QB/team/injury-group inputs). For every backtest game and side this calls the live
``stats_residual.departures`` with: snaps strictly before the game week (S-1..S), the week's
injury report, and the nflverse weekly roster index of season S (``members`` uses the latest
snapshot at or before the game week only). Output: ``depfeats.pkl`` {row_index: (h, a, names)}.
"""

import os, sys, pickle
from collections import defaultdict

sys.path.insert(0, os.environ.get("GBSV_SRC", "/workspace/resid_wt/src"))
import pandas as pd
from gbsv_nfl.models import stats_residual as R
from gbsv_nfl.providers.nflverse_injuries import normalize_injuries_csv
from gbsv_nfl.providers.nflverse_rosters import parse_weekly_roster_csv
from gbsv_nfl.providers.nflverse_snap_counts import parse_snap_counts_csv

C = os.environ.get("NFLVERSE_CACHE", "/workspace/feat1018/cache/")
RO = os.environ.get("ROSTER_DIR", "/workspace/resid_data/rosters/")
B = pd.concat(
    [pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
    + [pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")]
)
g = pd.read_csv(C + "games.csv", low_memory=False)[["game_id", "home_team", "away_team"]]
D = B.merge(g, on="game_id").reset_index(drop=True)
out = {}
for S in range(2017, 2027):
    snaps = [
        *parse_snap_counts_csv(open(C + f"snap_counts_{S - 1}.csv", "rb").read()),
        *parse_snap_counts_csv(open(C + f"snap_counts_{S}.csv", "rb").read()),
    ]
    by_team = defaultdict(list)
    for r in snaps:
        by_team[R._ALIASES.get(r.team, r.team)].append(r)
    inj = normalize_injuries_csv(open(C + f"injuries_{S}.csv", "rb").read(), season=S)
    inj_by = defaultdict(list)
    for i in inj:
        inj_by[(R._ALIASES.get(i.team_id, i.team_id), i.week)].append(i)
    idx = R.RosterIndex(parse_weekly_roster_csv(open(RO + f"roster_weekly_{S}.csv", "rb").read()))
    n = 0
    for i, r in D[D.season == S].iterrows():
        wk = int(r.week)
        res = []
        for team in (r.home_team, r.away_team):
            t = R._ALIASES.get(team, team)
            res.append(R.departures(by_team[t], idx, inj_by[(t, wk)], team=t, season=S, week=wk))
        out[i] = (res[0][0], res[1][0], res[0][1], res[1][1])
        n += bool(res[0][1] or res[1][1])
    print(S, "games with a departure:", n, flush=True)
pickle.dump(out, open("depfeats.pkl", "wb"))
