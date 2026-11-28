# ruff: noqa
# Live-code backtest for the qb/injury residual (docs/audits/STATS_IMPROVEMENT_2026-10-21.md).
import sys, pickle, json

sys.path.insert(0, "/workspace/nfl_gbsv_AZDO/src")
import numpy as np, pandas as pd
from types import SimpleNamespace as NS
from gbsv_nfl.pipeline.board import _apply_qb_injury_residual
from gbsv_nfl.models import stats_residual as R
from gbsv_nfl.providers.nflverse_snap_counts import parse_snap_counts_csv
from gbsv_nfl.providers.nflverse_injuries import normalize_injuries_csv

C = "/workspace/feat1018/cache/"
B = pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")
g = pd.read_csv(C + "games.csv", low_memory=False)
B = B.merge(g[["game_id", "home_team", "away_team"]], on="game_id")
qe = [q for y in (2024, 2025, 2026) for q in pickle.load(open(f"qb_{y}.pkl", "rb"))]
sn = [
    *parse_snap_counts_csv(open(C + "snap_counts_2025.csv", "rb").read()),
    *parse_snap_counts_csv(open(C + "snap_counts_2026.csv", "rb").read()),
]
inj = normalize_injuries_csv(open(C + "injuries_2026.csv", "rb").read(), season=2026)
rows = pickle.load(open("rawfeats.pkl", "rb"))
c = R.COEFS
# expected adj from backtest raw features for 2026 rows
D = pd.concat(
    [pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
    + [B.drop(columns=["home_team", "away_team"])]
).reset_index(drop=True)
exp = {}
for r in rows:
    if D.season[r["i"]] == 2026:
        f = R.features(r["hq"], r["aq"], r["htc"], r["atc"], r["ha"], r["aa"], c["fill"])
        exp[D.game_id[r["i"]]] = R.margin_adjustment(f)
diffs = []
for _, r in B.iterrows():
    t = NS(
        game_id=r.game_id,
        season=2026,
        week=int(r.week),
        home=r.home_team,
        away=r.away_team,
        home_qb=r.qb_home,
        away_qb=r.qb_away,
        home_qb_id=None,
        away_qb_id=None,
    )
    pred = {
        "game_id": r.game_id,
        "components": {"joint": {"qb_names": [r.qb_home, r.qb_away]}},
        "ensemble": {
            "home_margin": r.pred_margin,
            "home_points": 20.0,
            "away_points": 20.0,
            "home_win_prob_method": "platt_margin_2018_2022",
        },
        "_margins": [1.0],
    }
    _apply_qb_injury_residual(pred, [t], qe, sn, inj)
    diffs.append(
        pred["components"]["qb_injury_residual"]["home_margin_adjustment"] - exp[r.game_id]
    )
print("games", len(diffs), "max abs diff", max(map(abs, diffs)))
