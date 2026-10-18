"""Shared loading + scoring for score-gap research (market lines used ONLY for evaluation)."""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

OUT = os.environ.get("SCOREGAP_OUT", "/workspace/scoregap_out")
C = os.environ.get("NFLVERSE_CACHE", "/workspace/paper_trade/nflverse_cache") + "/"


def games() -> pd.DataFrame:
    g = pd.read_csv(C + "games.csv", low_memory=False)
    g = g[g.game_type.isin(["REG", "WC", "DIV", "CON", "SB"])]
    keep = [
        "game_id",
        "season",
        "week",
        "game_type",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "result",
        "total",
        "spread_line",
        "total_line",
        "roof",
        "temp",
        "wind",
        "home_qb_name",
        "away_qb_name",
        "div_game",
        "location",
    ]
    return g[keep].rename(columns={"result": "act_margin", "total": "act_total"})


def load(mode: str = "sched", seasons=range(2017, 2027)) -> pd.DataFrame:
    parts = [
        pd.read_csv(f"{OUT}/bt_{mode}_{s}.csv")
        for s in seasons
        if os.path.exists(f"{OUT}/bt_{mode}_{s}.csv")
    ]
    d = pd.concat(parts, ignore_index=True)
    return d.merge(games().drop(columns=["season", "week"]), on="game_id", how="left")


def z(w: int, n: int) -> float:
    return (w - n / 2) / math.sqrt(n / 4) if n else float("nan")


def score(d: pd.DataFrame, m: str = "pred_margin", t: str = "pred_total") -> dict:
    """MAE vs actual for model and close, plus ATS / O-U vs the close (pushes, 0-edge dropped)."""
    out = {"n": len(d)}
    out["margin_mae"] = float(np.mean(np.abs(d[m] - d.act_margin)))
    out["close_margin_mae"] = float(np.mean(np.abs(d.spread_line - d.act_margin)))
    out["total_mae"] = float(np.mean(np.abs(d[t] - d.act_total)))
    out["close_total_mae"] = float(np.mean(np.abs(d.total_line - d.act_total)))
    edge = d[m] - d.spread_line
    cov = d.act_margin - d.spread_line
    k = (edge != 0) & (cov != 0)
    w = int(((np.sign(edge) == np.sign(cov)) & k).sum())
    n = int(k.sum())
    out.update(ats_w=w, ats_n=n, ats_pct=w / n, ats_z=z(w, n))
    edge = d[t] - d.total_line
    ou = d.act_total - d.total_line
    k = (edge != 0) & (ou != 0)
    w = int(((np.sign(edge) == np.sign(ou)) & k).sum())
    n = int(k.sum())
    out.update(ou_w=w, ou_n=n, ou_pct=w / n, ou_z=z(w, n))
    # paired gap to close: model abs err - close abs err (positive = model worse), with SE
    for kind, pred, line, act in (
        ("margin", m, "spread_line", "act_margin"),
        ("total", t, "total_line", "act_total"),
    ):
        gap = np.abs(d[pred] - d[act]) - np.abs(d[line] - d[act])
        out[f"{kind}_gap"] = float(gap.mean())
        out[f"{kind}_gap_se"] = float(gap.std(ddof=1) / math.sqrt(len(gap)))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
