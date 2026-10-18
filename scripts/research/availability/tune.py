"""Tune + freeze the availability / projected-QB / wind layer on <= 2022 only.

Residual median (LAD) layer on the pregame production base. CV: expanding folds 2019-22
(train from 2017). Grid inside each group; forward selection across groups, min gain 0.01.
Writes frozen.json. Asserts that no season > 2022 is loaded into the fit.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from common_avail import OUT, avail_feats, base, qb_feats, wind_feats
from sklearn.linear_model import QuantileRegressor

warnings.filterwarnings("ignore")
FOLDS = (2019, 2020, 2021, 2022)
MIN_GAIN = 0.01
Y = {"margin": ("act_margin", "pred_margin"), "total": ("act_total", "pred_total")}


FIT_INTERCEPT = True  # chosen per target by CV below (season-level total bias is non-stationary)


def lad(x, y):
    return QuantileRegressor(
        quantile=0.5, alpha=0.0, solver="highs", fit_intercept=FIT_INTERCEPT
    ).fit(x, y)


def make(d: pd.DataFrame, chosen: list[dict], kind: str) -> pd.DataFrame:
    parts = []
    for c in chosen:
        if c["group"] == "qb":
            q = qb_feats(d, c["h"], c["k"], c["r"])
            parts.append(q[["qbd_d"] if kind == "margin" else ["qbd_s"]])
        elif c["group"] == "avail":
            parts.append(avail_feats(d, c["variant"], c["collapse"], kind))
        elif c["group"] == "wind":
            parts.append(wind_feats(d)[c["cols"]])
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=d.index)


def cv(d: pd.DataFrame, chosen: list[dict], kind: str) -> float:
    y, b = Y[kind]
    x = make(d, chosen, kind)
    errs = []
    for f in FOLDS:
        tr, te = d.season < f, d.season == f
        t = d.loc[tr, y] - d.loc[tr, b]
        if x.shape[1] == 0:
            p = np.zeros(te.sum())
        else:
            p = lad(x[tr].to_numpy(), t.to_numpy()).predict(x[te].to_numpy())
        errs.append(np.abs(d.loc[te, b].to_numpy() + p - d.loc[te, y].to_numpy()))
    return float(np.concatenate(errs).mean())


def select(d: pd.DataFrame, kind: str) -> dict:
    cands: dict[str, tuple[float, dict]] = {}
    best = None
    for h, k, r in itertools.product((4, 8, 16), (50, 150, 300), (-0.1, -0.05, 0.0)):
        c = {"group": "qb", "h": h, "k": k, "r": r}
        s = cv(d, [c], kind)
        if best is None or s < best[0]:
            best = (s, c)
    cands["qb"] = best
    best = None
    for variant, collapse in itertools.product(("exp", "rel"), ("groups", "offdef", "one")):
        c = {"group": "avail", "variant": variant, "collapse": collapse}
        s = cv(d, [c], kind)
        if best is None or s < best[0]:
            best = (s, c)
    cands["avail"] = best
    if kind == "total":
        best = None
        for cols in (
            ["wind_h10"],
            ["wind_h10", "wind_h15"],
            ["wind_h10", "wind_h15", "wind_h20"],
            ["wind_h10", "wind_h15", "wind_h20", "precip"],
        ):
            c = {"group": "wind", "cols": cols}
            s = cv(d, [c], kind)
            if best is None or s < best[0]:
                best = (s, c)
        cands["wind"] = best
    cur = cv(d, [], kind)
    path = [("base", cur)]
    chosen: list[dict] = []
    remaining = dict(cands)
    while remaining:
        trial = {g: cv(d, [*chosen, c[1]], kind) for g, c in remaining.items()}
        g = min(trial, key=trial.get)
        if cur - trial[g] < MIN_GAIN:
            break
        chosen.append(remaining.pop(g)[1])
        cur = trial[g]
        path.append((g, cur))
    return {
        "group_cv": {g: v[0] for g, v in cands.items()},
        "group_best": {g: v[1] for g, v in cands.items()},
        "base_cv": path[0][1],
        "path": path,
        "selected": chosen,
        "final_cv": cur,
    }


def main() -> None:
    global FIT_INTERCEPT
    d = base("pregame")
    d = d[(d.season >= 2017) & (d.season <= 2022)].copy()
    assert d.season.max() <= 2022
    res: dict = {}
    for kind in ("margin", "total"):
        runs = {}
        for icpt in (True, False):
            FIT_INTERCEPT = icpt
            runs[icpt] = select(d, kind)
        icpt = min(runs, key=lambda k: runs[k]["final_cv"])
        FIT_INTERCEPT = icpt
        r = runs[icpt]
        y, b = Y[kind]
        x = make(d, r["selected"], kind)
        coefs = None
        if x.shape[1]:
            m = lad(x.to_numpy(), (d[y] - d[b]).to_numpy())
            coefs = {
                "intercept": float(m.intercept_) if icpt else 0.0,
                **dict(zip(x.columns, map(float, m.coef_), strict=True)),
            }
        res[kind] = {
            **r,
            "fit_intercept": icpt,
            "coefs": coefs,
            "alt_no_choice": {str(k): v["final_cv"] for k, v in runs.items()},
            "alt_runs": {
                str(k): {kk: v[kk] for kk in ("group_cv", "path")} for k, v in runs.items()
            },
        }
    # Variant B (pre-registered amendment, before any test scoring): the requested nonlinear
    # wind effect forced into the totals layer (best wind grid choice), same no-intercept LAD.
    FIT_INTERCEPT = res["total"]["fit_intercept"]
    wind_c = select(d, "total")["group_best"]["wind"]
    chosen_b = [*res["total"]["selected"], wind_c]
    x = make(d, chosen_b, "total")
    m = lad(x.to_numpy(), (d.act_total - d.pred_total).to_numpy())
    res["total_wind_forced"] = {
        "selected": chosen_b,
        "fit_intercept": FIT_INTERCEPT,
        "cv": cv(d, chosen_b, "total"),
        "coefs": {
            "intercept": float(m.intercept_) if FIT_INTERCEPT else 0.0,
            **dict(zip(x.columns, map(float, m.coef_), strict=True)),
        },
    }
    res["fit_seasons"] = [2017, 2022]
    Path(f"{OUT}/frozen.json").write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {
                k: {
                    kk: res[k][kk]
                    for kk in ("fit_intercept", "path", "coefs", "alt_no_choice", "alt_runs")
                }
                for k in ("margin", "total")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
