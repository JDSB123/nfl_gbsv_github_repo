"""Step 2: where does the full joint path lose to the close? (2023-25, sched mode).

For each segment: n, model MAE, close MAE, gap (model-close) and contribution of the segment to
the overall gap (segment gap sum / all games). Margin and total separately.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import OUT, games, load

TEST = (2023, 2025)


def qb_change_flags(g: pd.DataFrame) -> pd.DataFrame:
    """Actual starter differs from the team's starter in its previous game (any season)."""
    rows = []
    for side in ("home", "away"):
        rows.append(
            g[["game_id", "season", "week", f"{side}_team", f"{side}_qb_name"]]
            .set_axis(["game_id", "season", "week", "team", "qb"], axis=1)
            .assign(side=side)
        )
    t = pd.concat(rows).sort_values(["team", "season", "week"])
    t["prev"] = t.groupby("team").qb.shift()
    t["chg"] = (t.qb != t.prev) & t.prev.notna()
    p = t.pivot_table(index="game_id", columns="side", values="chg", aggfunc="first")
    return p.rename(columns={"home": "qbchg_home", "away": "qbchg_away"}).reset_index()


def seg_table(d: pd.DataFrame, seg: pd.Series, m="pred_margin", t="pred_total") -> pd.DataFrame:
    N = len(d)
    out = []
    for name, idx in d.groupby(seg, observed=True).groups.items():
        x = d.loc[idx]
        gm = np.abs(x[m] - x.act_margin) - np.abs(x.spread_line - x.act_margin)
        gt = np.abs(x[t] - x.act_total) - np.abs(x.total_line - x.act_total)
        out.append(
            dict(
                segment=str(name),
                n=len(x),
                m_mae=np.abs(x[m] - x.act_margin).mean(),
                m_close=np.abs(x.spread_line - x.act_margin).mean(),
                m_gap=gm.mean(),
                m_gap_se=gm.std(ddof=1) / np.sqrt(len(x)),
                m_contrib=gm.sum() / N,
                t_mae=np.abs(x[t] - x.act_total).mean(),
                t_close=np.abs(x.total_line - x.act_total).mean(),
                t_gap=gt.mean(),
                t_gap_se=gt.std(ddof=1) / np.sqrt(len(x)),
                t_contrib=gt.sum() / N,
            )
        )
    return pd.DataFrame(out).round(3)


def main(mode: str = "sched") -> None:
    d = load(mode)
    d = d[d.season.between(*TEST)].copy()
    g = games()
    d = d.merge(qb_change_flags(g), on="game_id", how="left")
    pg = pd.read_csv(f"{OUT}/pbp_games.csv")
    d = d.merge(pg, on="game_id", how="left")
    blind = load("blind")[["game_id", "pred_margin", "pred_total"]].rename(
        columns={"pred_margin": "blind_margin", "pred_total": "blind_total"}
    )
    d = d.merge(blind, on="game_id", how="left")
    segs = {}
    qc = d.qbchg_home.fillna(False).astype(bool) | d.qbchg_away.fillna(False).astype(bool)
    segs["qb_change_any"] = np.where(qc, "QB change", "same QB")
    segs["qb_backup_flag"] = np.where(d.qbadj_backup_sum > 0, "backup starting", "no backup")
    segs["qb_override_injury"] = np.where(d.qb_override.fillna("") != "", "override", "none")
    q = d.f_inj_d.abs()
    segs["injury_diff_quartile"] = pd.qcut(q, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    segs["phase"] = pd.cut(
        d.week, [0, 4, 9, 13, 18, 30], labels=["wk1-4", "wk5-9", "wk10-13", "wk14-18", "playoffs"]
    )
    am = d.act_margin.abs()
    segs["final_margin"] = pd.cut(
        am, [-1, 3, 7, 13, 20, 99], labels=["0-3", "4-7", "8-13", "14-20", "21+"]
    )
    segs["garbage_time"] = np.where(d.garbage, "decided early", "competitive")
    outdoor = ~d.roof.isin(["dome", "closed"])
    segs["weather"] = np.select(
        [~outdoor, outdoor & (d.wind >= 15), outdoor & (d.temp < 32)],
        ["dome/closed", "wind>=15", "temp<32"],
        "outdoor normal",
    )
    err = (d.pred_margin - d.act_margin).abs()
    segs["miss_size"] = pd.qcut(
        err.rank(method="first"),
        [0, 0.5, 0.9, 0.95, 1],
        labels=["bottom 50%", "50-90%", "90-95%", "top 5%"],
    )
    segs["model_vs_close_disagree"] = pd.cut(
        (d.pred_margin - d.spread_line).abs(),
        [-1, 1, 2, 3, 5, 99],
        labels=["<=1", "1-2", "2-3", "3-5", ">5"],
    )
    res = {}
    for k, s in segs.items():
        res[k] = seg_table(d, pd.Series(s, index=d.index)).to_dict("records")
    # garbage-time counterfactual: score both model and close against the decided score
    gm = d.assign(act_margin=d.decided_margin, act_total=d.decided_total)
    dec = gm[gm.garbage]
    res["vs_decided_score_garbage_games"] = dict(
        n=len(dec),
        model_final=float((dec.pred_margin - d.loc[dec.index].act_margin).abs().mean()),
        close_final=float((dec.spread_line - d.loc[dec.index].act_margin).abs().mean()),
        model_decided=float((dec.pred_margin - dec.act_margin).abs().mean()),
        close_decided=float((dec.spread_line - dec.act_margin).abs().mean()),
    )
    # QB knowledge value
    res["qb_knowledge"] = dict(
        sched_margin_mae=float(err.mean()),
        blind_margin_mae=float((d.blind_margin - d.act_margin).abs().mean()),
        qb_change_sched=float(err[qc].mean()),
        qb_change_blind=float((d.blind_margin - d.act_margin).abs()[qc].mean()),
        qb_change_close=float((d.spread_line - d.act_margin).abs()[qc].mean()),
        n_qb_change=int(qc.sum()),
    )
    # Is there info beyond the close? actual ~ close + b*(model-close)
    for kind, p, ln, a in (
        ("margin", "pred_margin", "spread_line", "act_margin"),
        ("total", "pred_total", "total_line", "act_total"),
    ):
        x = (d[p] - d[ln]).values
        y = (d[a] - d[ln]).values
        b = float(x @ y / (x @ x))
        se = float(np.sqrt(((y - b * x) ** 2).sum() / (len(x) - 1) / (x @ x)))
        res[f"{kind}_info_beyond_close"] = dict(
            beta=b,
            se=se,
            z=b / se,
            mean_abs_disagreement=float(np.abs(x).mean()),
            corr_model_close=float(np.corrcoef(d[p], d[ln])[0, 1]),
        )
    # top misses
    top = d.assign(err=err).nlargest(15, "err")[
        [
            "game_id",
            "pred_margin",
            "spread_line",
            "act_margin",
            "qb_home",
            "qb_away",
            "qbchg_home",
            "qbchg_away",
            "garbage",
        ]
    ]
    res["largest_margin_misses"] = top.round(2).to_dict("records")
    Path(f"{OUT}/decompose_{mode}.json").write_text(json.dumps(res, indent=1, default=str))
    for k, v in res.items():
        print("==", k)
        print(pd.DataFrame(v).to_string() if isinstance(v, list) else json.dumps(v, default=str))


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
