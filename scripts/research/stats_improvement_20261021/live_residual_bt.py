# ruff: noqa
# Live-code backtest for the qb/injury residual (docs/audits/STATS_IMPROVEMENT_2026-10-21.md).
"""Live-code backtest: features from gbsv_nfl.models.stats_residual on the same input
windows production loads (pbp S-2..S, snaps S-1..S, injuries S), walk-forward ridge."""

import sys, pickle, json

sys.path.insert(0, "/workspace/nfl_gbsv_AZDO/src")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from gbsv_nfl.models import stats_residual as R
from gbsv_nfl.providers.nflverse_snap_counts import parse_snap_counts_csv
from gbsv_nfl.providers.nflverse_injuries import normalize_injuries_csv

C = "/workspace/feat1018/cache/"
B = pd.concat(
    [pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
    + [pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")]
)
g = pd.read_csv(C + "games.csv", low_memory=False)[
    ["game_id", "home_team", "away_team", "home_score", "away_score"]
]
D = B.merge(g, on="game_id").reset_index(drop=True)
QB = {y: pickle.load(open(f"qb_{y}.pkl", "rb")) for y in range(2015, 2027)}
SN = {
    y: parse_snap_counts_csv(open(C + f"snap_counts_{y}.csv", "rb").read())
    for y in range(2015, 2027)
}
IN = {
    y: normalize_injuries_csv(open(C + f"injuries_{y}.csv", "rb").read(), season=y)
    for y in range(2015, 2027)
}
rows = []
for S in range(2017, 2027):
    qe = [q for y in (S - 2, S - 1, S) for q in QB[y]]
    sn = [*SN[S - 1], *SN[S]]
    inj = IN[S]
    keys = sorted({(q.season, q.week) for q in qe} | {(S, int(w)) for w in D[D.season == S].week})
    wi = {k: i for i, k in enumerate(keys)}
    for wk, grp in D[D.season == S].groupby("week"):
        now = wi[(S, int(wk))]
        val = R.qb_form(qe, wi, now)
        tc = R.team_cpoe(qe, wi, now)
        for i, r in grp.iterrows():
            h = val(r.qb_home if isinstance(r.qb_home, str) else None)
            a = val(r.qb_away if isinstance(r.qb_away, str) else None)
            ha = R.group_absences(sn, inj, team=r.home_team, season=S, week=int(wk))
            aa = R.group_absences(sn, inj, team=r.away_team, season=S, week=int(wk))
            rows.append(
                dict(i=i, hq=h, aq=a, htc=tc(r.home_team), atc=tc(r.away_team), ha=ha, aa=aa)
            )
    print(S, flush=True)
pickle.dump(rows, open("rawfeats.pkl", "wb"))
