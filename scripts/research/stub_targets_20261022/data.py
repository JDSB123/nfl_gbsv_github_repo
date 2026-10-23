"""Join walk-forward stats_ensemble_v5_joint pregame predictions with segment actuals.

Inputs (box research outputs; no market lines enter the predictions):
  BT_DIR/bt_pregame_<season>.csv  production-path walk-forward (scripts/research/score_gap/
                                  backtest_joint.py --mode pregame), 2017-2026
  SEG                             nflverse pbp segment scores (q1/h1/fg), 2015-2026
  FEATS                           pipeline features.json (stub baseline join + closes)
  PREDS                           pipeline predictions.json (current stub-quality artifacts)
"""

from __future__ import annotations

import json
import os

import pandas as pd

BT_DIR = os.environ.get("BT_DIR", "/workspace/scoregap_out")
SEG = os.environ.get("SEG", "/workspace/qg/games_seg.csv")
FEATS = os.environ.get("FEATS", "/workspace/qg/feats.json")
PREDS = os.environ.get("PREDS", "/workspace/qg/preds.json")
AL = {"STL": "LA", "SD": "LAC", "OAK": "LV"}
TARGETS = ("home_win", "home_win_1h", "home_win_1q", "over_1q", "away_team_total_1q")


def _nv_id(season: int, week: int, away: str, home: str) -> str:
    return f"{season}_{int(week):02d}_{AL.get(away, away)}_{AL.get(home, home)}"


def load() -> pd.DataFrame:
    bt = pd.concat(
        [pd.read_csv(f"{BT_DIR}/bt_pregame_{s}.csv") for s in range(2017, 2027)],
        ignore_index=True,
    )[["game_id", "season", "week", "pred_margin", "pred_total"]]
    seg = pd.read_csv(SEG)[["game_id", "q1_h", "q1_a", "h1_h", "h1_a", "fg_h", "fg_a"]]
    df = bt.merge(seg, on="game_id", how="inner")
    df["pred_home"] = (df.pred_total + df.pred_margin) / 2
    df["pred_away"] = (df.pred_total - df.pred_margin) / 2

    with open(FEATS) as fh:
        feats = json.load(fh)
    fmap = {}
    for r in feats:
        nv = _nv_id(r["season"], r["week"], r["away_team_id"], r["home_team_id"])
        fmap[r["game_id"]] = (nv, r.get("market_home_prob_novig"))
    stub: dict[tuple[str, str], dict] = {}
    with open(PREDS) as fh:
        preds = json.load(fh)
    for p in preds:
        if p.get("target") in TARGETS and p["game_id"] in fmap:
            stub[(fmap[p["game_id"]][0], p["target"])] = p
    for t in TARGETS:
        col_p, col_mu = f"stub_p_{t}", f"stub_mu_{t}"
        df[col_p] = [stub.get((g, t), {}).get("p_calibrated") for g in df.game_id]
        df[col_mu] = [stub.get((g, t), {}).get("mu") for g in df.game_id]
    market = {v[0]: v[1] for v in fmap.values()}
    df["market_home_prob_novig"] = [market.get(g) for g in df.game_id]
    return df
