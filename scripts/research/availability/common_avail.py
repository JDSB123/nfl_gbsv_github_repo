"""Feature assembly shared by tune.py (<=2022 only) and evaluate.py (frozen model)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "score_gap"))
from common import C, load

OUT = os.environ.get("AVAIL_OUT", "/workspace/scoregap_out/avail")
GROUPS = ("OL", "WR", "TE", "RB", "DL", "LB", "CB", "S")
OFF, DEF = ("OL", "WR", "TE", "RB"), ("DL", "LB", "CB", "S")
WX_2026 = os.environ.get("OM_2026", "/workspace/scoregap_out/open_meteo_2026.csv")


def base(mode: str = "pregame") -> pd.DataFrame:
    d = load(mode)
    d = d.merge(pd.read_pickle(f"{OUT}/feat_avail.pkl"), on="game_id", how="left")
    q = pd.read_pickle(f"{OUT}/feat_qbproj.pkl")
    qh = q[q.side == "h"].drop(columns=["side", "season", "week", "wi"]).add_prefix("qh_")
    qa = q[q.side == "a"].drop(columns=["side", "season", "week", "wi"]).add_prefix("qa_")
    d = d.merge(qh.rename(columns={"qh_game_id": "game_id"}), on="game_id", how="left")
    d = d.merge(qa.rename(columns={"qa_game_id": "game_id"}), on="game_id", how="left")
    om = pd.concat([pd.read_csv(C + "open_meteo_kickoff.csv"), pd.read_csv(WX_2026)])
    d = d.merge(om[["game_id", "om_wind_mph", "om_precip_mm"]], on="game_id", how="left")
    return d.fillna({c: 0.0 for c in d.columns if c.startswith(("exp_", "rel_"))})


def pmiss_table() -> tuple[dict, dict]:
    t = json.loads(Path(f"{OUT}/pmiss_table.json").read_text())
    return t["table"], t["fallback"]


def qb_feats(d: pd.DataFrame, h: int, k: float, r: float) -> pd.DataFrame:
    table, fb = pmiss_table()
    out = pd.DataFrame(index=d.index)
    delta = {}
    for s in ("h", "a"):

        def v(col, s=s):
            return (d[f"q{s}_{col}_se{h}"] + k * r) / (d[f"q{s}_{col}_sn{h}"] + k)

        st, pr = d[f"q{s}_proj_status"].fillna("none"), d[f"q{s}_proj_practice"].fillna("none")
        pm = np.array(
            [
                table.get(f"{a}|{b}|1", fb.get(f"{a}|1", 0.0)) if a == "Questionable" else 0.0
                for a, b in zip(st, pr, strict=True)
            ]
        )
        has_b = d[f"q{s}_backup"].notna().to_numpy()
        pm = np.where(has_b, pm, 0.0)
        exp_v = (1 - pm) * v("proj") + pm * v("backup")
        delta[s] = np.where(d[f"q{s}_last"].notna(), exp_v - v("last"), 0.0)
    out["qbd_d"] = delta["h"] - delta["a"]
    out["qbd_s"] = delta["h"] + delta["a"]
    return out


def avail_feats(d: pd.DataFrame, variant: str, collapse: str, kind: str) -> pd.DataFrame:
    """variant: exp | rel. collapse: groups | offdef | one. kind: margin (h-a) | total (h+a).

    For margin, the home offense and away defense both matter, so features are (home missing -
    away missing) per group. The layer learns the sign and weight of each group."""
    out = pd.DataFrame(index=d.index)
    sets = (
        {g: (g,) for g in GROUPS}
        if collapse == "groups"
        else {"off": OFF, "def": DEF}
        if collapse == "offdef"
        else {"all": GROUPS}
    )
    for name, gs in sets.items():
        h = sum(d[f"{variant}_{g}_h"] for g in gs)
        a = sum(d[f"{variant}_{g}_a"] for g in gs)
        out[f"av_{name}"] = h - a if kind == "margin" else h + a
    sk_h = sum(d[f"{variant}_epa_{g}_h"] for g in ("WR", "TE", "RB"))
    sk_a = sum(d[f"{variant}_epa_{g}_a"] for g in ("WR", "TE", "RB"))
    out["av_skill_epa"] = sk_h - sk_a if kind == "margin" else sk_h + sk_a
    return out


def wind_feats(d: pd.DataFrame) -> pd.DataFrame:
    outdoor = d.roof.isin(["outdoors", "open"]).astype(float)
    w = d.om_wind_mph.fillna(0.0)
    return pd.DataFrame(
        {
            "wind_h10": outdoor * np.maximum(w - 10, 0),
            "wind_h15": outdoor * np.maximum(w - 15, 0),
            "wind_h20": outdoor * np.maximum(w - 20, 0),
            "precip": outdoor * (d.om_precip_mm.fillna(0.0) >= 1.0),
        },
        index=d.index,
    )
