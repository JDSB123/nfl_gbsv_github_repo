"""Step 3: candidate improvements, tuned ONLY on <=2022, tested once on 2023-25 (2026 unused).

Base = production full joint path (sched mode walk-forward, backtest_joint.py).
Every candidate is a median (LAD) linear layer: actual ~ base + candidate features, because the
metric is MAE. Selection: expanding-window CV, folds 2019..2022 (train 2017..fold-1), pooled
CV MAE. Hyperparameter grids (decay tau / offseason gap / ridge lambda; QB halflife / shrink /
replacement; early-season tau) are chosen inside each group by CV. Groups are then combined by
forward selection with a minimum CV gain of 0.01 pts. The final layer is refit on 2017-2022 and
scored once on 2023-2025.

Caveat: the production stack coefficients were fit on 2016-2022, so base predictions on
2017-2022 are partly in-sample; component-only refits (Elo/Massey/ridge/Poisson/elo_v2 ratings,
which have no fitted stack weights) avoid that.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from common import OUT, load, score
from sklearn.linear_model import QuantileRegressor

warnings.filterwarnings("ignore")
FOLDS = (2019, 2020, 2021, 2022)
MIN_GAIN = 0.01


def build() -> pd.DataFrame:
    d = load("sched")
    for f in ("feat_oppadj", "feat_pace", "feat_qb"):
        d = d.merge(pd.read_pickle(f"{OUT}/{f}.pkl"), on="game_id", how="left")
    d["outdoor"] = (~d.roof.isin(["dome", "closed"])).astype(float)
    d["wind15"] = d.outdoor * (d.wind.fillna(0) >= 15)
    d["wind_x"] = d.outdoor * np.maximum(d.wind.fillna(0) - 10, 0)
    d["neutral"] = (d.location == "Neutral").astype(float)
    return d


def qb_feats(d: pd.DataFrame, h: int, k: float, r: float, rb: float) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    v = {}
    for side in ("h", "a"):
        rr = np.where(d[f"q{side}_backup"] > 0, rb, r)
        v[side] = (d[f"q{side}_se{h}"] + k * rr) / (d[f"q{side}_sn{h}"] + k)
        pv = (d[f"p{side}_se{h}"] + k * r) / (d[f"p{side}_sn{h}"] + k)
        out[f"drop_{side}"] = np.where(d[f"q{side}_new"] > 0, v[side] - pv, 0.0)
    out["qbv_d"] = v["h"] - v["a"]
    out["qbv_s"] = v["h"] + v["a"]
    out["drop_d"] = out.drop_h - out.drop_a
    out["drop_s"] = out.drop_h + out.drop_a
    out["backup_d"] = d.qh_backup - d.qa_backup
    out["backup_s"] = d.qh_backup + d.qa_backup
    return out


def lad(x: np.ndarray, y: np.ndarray) -> QuantileRegressor:
    return QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(x, y)


BASE = {"act_margin": "pred_margin", "act_total": "pred_total"}


def cv(
    d: pd.DataFrame, y: str, cols: list[str], extra: pd.DataFrame | None = None, refit: bool = False
) -> float:
    """Pooled expanding-window CV MAE. Default: residual layer (base kept at weight 1, LAD on
    actual-base). ``refit=True``: free LAD weights on ``cols`` (ensemble weight refit)."""
    base = BASE[y]
    if not refit:
        cols = [c for c in cols if c != base]
    x_all = d[cols] if extra is None else pd.concat([d[cols], extra], axis=1)
    off = 0.0 if refit else d[base]
    target = d[y] - off
    errs = []
    for f in FOLDS:
        tr = (d.season >= 2017) & (d.season < f)
        te = d.season == f
        if x_all.shape[1] == 0:
            pr = np.full(te.sum(), np.median(target[tr]))  # intercept-only residual
        else:
            m = lad(x_all[tr].to_numpy(), target[tr].to_numpy())
            pr = m.predict(x_all[te].to_numpy())
        errs.append(
            np.abs(pr + (0.0 if refit else d.loc[te, base].to_numpy()) - d.loc[te, y].to_numpy())
        )
    return float(np.concatenate(errs).mean())


def cv_identity(d: pd.DataFrame, y: str, p: str) -> float:
    te = d.season.isin(FOLDS)
    return float(np.abs(d.loc[te, p] - d.loc[te, y]).mean())


def early(d: pd.DataFrame, tau: float, col: str, center: float = 0.0) -> pd.Series:
    w = np.exp(-(d.week.clip(upper=18) - 1) / tau)
    return (d[col] - center) * w


def main() -> None:
    d = build()
    d = d[d.season <= 2025].copy()
    dev = d[d.season <= 2022].copy()
    res: dict = {"protocol": __doc__.strip().splitlines()[0], "margin": {}, "total": {}}

    # ---------------- margin ----------------
    y = "act_margin"
    R = res["margin"]
    R["base_identity"] = cv_identity(dev, y, "pred_margin")
    R["base_recal"] = cv(dev, y, ["pred_margin"], refit=True)
    R["base_intercept_only"] = cv(dev, y, [])
    groups: dict[str, tuple[float, list[str], pd.DataFrame | None, dict]] = {}

    # ensemble weight refit (components only, no in-sample stack outputs), +/- elo_v2
    comp = [
        "elo_c",
        "massey_c",
        "od_m_c",
        "po_m_c",
        "f_epa_m",
        "f_sr_m",
        "f_qb_epa_d",
        "f_inj_d",
        "f_cont_d",
        "f_epa_d",
        "f_sr_d",
        "f_qb_h",
        "f_qb_a",
        "qbadj_qb_value_diff",
    ]
    for name, cols in {
        "refit_components": comp,
        "refit_components_elo_v2": [*comp, "elo_v2"],
        "refit_components_elo_v2_only": [c for c in comp if c != "elo_c"] + ["elo_v2"],
        "stack_plus_elo_v2": ["pred_margin", "elo_v2"],
    }.items():
        R[name] = cv(dev, y, cols, refit=True)
        groups[name] = (R[name], cols, None, {"refit": True})

    # QB adjustment grid
    best = None
    for h, k, r, rb in itertools.product(
        (4, 8, 16, 32), (50, 150, 300), (-0.1, -0.05, 0.0), (-0.2, -0.15, -0.1, -0.05)
    ):
        q = qb_feats(dev, h, k, r, rb)[["qbv_d", "drop_d", "backup_d"]]
        s = cv(dev, y, ["pred_margin"], q)
        if best is None or s < best[0]:
            best = (s, dict(h=h, k=k, r=r, rb=rb))
    R["qb_value_backup"] = best
    groups["qb"] = (best[0], [], None, {"qb": best[1], "qcols": ["qbv_d", "drop_d", "backup_d"]})

    # opponent-adjusted EPA with decay grid
    oa = [c for c in d.columns if c.startswith("epa_t") and c.endswith("_d")]
    best = None
    for c in oa:
        tag = c[:-2]
        cols = ["pred_margin", c, tag.replace("epa_", "sr_") + "_d"]
        s = cv(dev, y, cols)
        if best is None or s < best[0]:
            best = (s, cols)
    R["oppadj_epa"] = best
    groups["oppadj"] = (best[0], best[1], None, {})

    # early-season shrinkage of the margin toward the HFA-only prior (intercept)
    best = None
    for tau in (1, 2, 3, 4, 6):
        e = early(dev, tau, "pred_margin").rename("early_m").to_frame()
        s = cv(dev, y, ["pred_margin"], e)
        if best is None or s < best[0]:
            best = (s, tau)
    R["early_shrink"] = best
    groups["early"] = (best[0], [], None, {"early_tau": best[1]})
    res["margin_groups_cv"] = {k: v[0] for k, v in groups.items()}

    # ---------------- totals ----------------
    y = "act_total"
    T = res["total"]
    T["base_identity"] = cv_identity(dev, y, "pred_total")
    T["base_recal"] = cv(dev, y, ["pred_total"], refit=True)
    T["base_intercept_only"] = cv(dev, y, [])
    tgroups: dict = {}
    tcomp = [
        "v3_total",
        "v1_total",
        "f_od_t",
        "f_po_t",
        "f_epa_t",
        "f_sr_t",
        "f_qb_epa_s",
        "qbadj_qb_value_sum",
        "qbadj_backup_sum",
        "f_dome",
        "f_cold",
        "f_div",
        "f_cont_s",
    ]
    T["refit_components"] = cv(dev, y, tcomp, refit=True)
    tgroups["refit_components"] = (T["refit_components"], tcomp, {"refit": True})
    best = None
    for tau in (4, 8, 16):
        for extra in (
            [f"plays_t{tau}_s"],
            [f"plays_t{tau}_s", f"secplay_t{tau}_s"],
            [f"plays_t{tau}_s", f"secplay_t{tau}_s", f"nohud_t{tau}_s"],
        ):
            s = cv(dev, y, ["pred_total", *extra])
            if best is None or s < best[0]:
                best = (s, ["pred_total", *extra])
    T["pace"] = best
    tgroups["pace"] = (best[0], best[1], {})
    best = None
    for c in [c for c in d.columns if c.startswith("epa_t") and c.endswith("_s")]:
        cols = ["pred_total", c, "pass" + c[3:], "rush" + c[3:]]
        s = cv(dev, y, cols)
        if best is None or s < best[0]:
            best = (s, cols)
    T["oppadj_epa"] = best
    tgroups["oppadj"] = (best[0], best[1], {})
    best = None
    for h, k, r, rb in itertools.product(
        (4, 8, 16, 32), (50, 150, 300), (-0.1, -0.05, 0.0), (-0.2, -0.15, -0.1, -0.05)
    ):
        q = qb_feats(dev, h, k, r, rb)[["qbv_s", "drop_s", "backup_s"]]
        s = cv(dev, y, ["pred_total"], q)
        if best is None or s < best[0]:
            best = (s, dict(h=h, k=k, r=r, rb=rb))
    T["qb_value_backup"] = best
    tgroups["qb"] = (best[0], [], {"qb": best[1], "qcols": ["qbv_s", "drop_s", "backup_s"]})
    T["weather"] = cv(dev, y, ["pred_total", "wind15", "wind_x"])
    tgroups["weather"] = (T["weather"], ["pred_total", "wind15", "wind_x"], {})
    lm = float(dev.act_total.mean())
    best = None
    for tau in (1, 2, 3, 4, 6):
        e = early(dev, tau, "pred_total", lm).rename("early_t").to_frame()
        s = cv(dev, y, ["pred_total"], e)
        if best is None or s < best[0]:
            best = (s, tau)
    T["early_shrink"] = best
    tgroups["early"] = (best[0], [], {"early_tau": best[1]})

    # ---------------- forward selection + single test ----------------
    def design(df: pd.DataFrame, chosen: list[tuple[str, list[str], dict]], kind: str):
        base = "pred_margin" if kind == "margin" else "pred_total"
        refit = any(c[2].get("refit") for c in chosen)
        parts = [df[[base]]] if refit else [df[[]]]
        for _, cols, meta in chosen:
            if cols:
                parts.append(df[[c for c in cols if c != base or refit]])
            if "qb" in meta:
                q = meta["qb"]
                parts.append(qb_feats(df, q["h"], q["k"], q["r"], q["rb"])[meta["qcols"]])
            if "early_tau" in meta:
                ctr = 0.0 if kind == "margin" else lm
                parts.append(early(df, meta["early_tau"], base, ctr).rename("early").to_frame())
        x = pd.concat(parts, axis=1)
        return x.loc[:, ~x.columns.duplicated()]

    def offset(df, chosen, kind):
        base = "pred_margin" if kind == "margin" else "pred_total"
        return 0.0 if any(c[2].get("refit") for c in chosen) else df[base].to_numpy()

    def fitpred(dtr, dte, ycol, chosen, kind):
        xtr, xte = design(dtr, chosen, kind), design(dte, chosen, kind)
        t = dtr[ycol].to_numpy() - offset(dtr, chosen, kind)
        if xtr.shape[1] == 0:
            return np.full(len(dte), 0.0) + offset(dte, chosen, kind), None, xtr
        m = lad(xtr.to_numpy(), t)
        return m.predict(xte.to_numpy()) + offset(dte, chosen, kind), m, xtr

    def cvx(df, ycol, chosen, kind):
        errs = []
        for f in FOLDS:
            tr, te = df[df.season < f], df[df.season == f]
            p, _, _ = fitpred(tr, te, ycol, chosen, kind)
            errs.append(np.abs(p - te[ycol].to_numpy()))
        return float(np.concatenate(errs).mean())

    final = {}
    for kind, ycol, gdict in (
        ("margin", "act_margin", {k: (v[0], v[1], v[3]) for k, v in groups.items()}),
        ("total", "act_total", tgroups),
    ):
        chosen: list = []
        cur = cvx(dev, ycol, chosen, kind)
        path = [("base_identity", cur)]
        remaining = dict(gdict)
        while remaining:
            trial = {
                k: cvx(dev, ycol, [*chosen, (k, v[1], v[2])], kind) for k, v in remaining.items()
            }
            k = min(trial, key=trial.get)
            if cur - trial[k] < MIN_GAIN:
                break
            chosen.append((k, remaining[k][1], remaining[k][2]))
            cur = trial[k]
            path.append((k, cur))
            remaining.pop(k)
        test = d[d.season.between(2023, 2025)]
        pred, m, x_dev = fitpred(dev, test, ycol, chosen, kind)
        final[kind] = dict(
            selected=[c[0] for c in chosen],
            cv_path=path,
            residual_layer=not any(c[2].get("refit") for c in chosen),
            coefs=None
            if m is None
            else dict(
                zip(x_dev.columns, np.round(m.coef_, 5).tolist(), strict=False),
                intercept=round(float(m.intercept_), 5),
            ),
            meta={c[0]: c[2] for c in chosen},
        )
        d.loc[test.index, f"best_{kind}"] = pred
    test = d[d.season.between(2023, 2025)].copy()
    final["test_2023_25"] = dict(
        base=score(test),
        best=score(test, "best_margin", "best_total"),
    )
    # Disclosure only (NOT used for selection): every candidate group fit on 2017-22 alone and
    # scored on 2023-25, so the reader can see what the selection rule left on the table.
    disc = {}
    test = d[d.season.between(2023, 2025)].copy()
    for kind, ycol, gdict in (
        ("margin", "act_margin", {k: (v[0], v[1], v[3]) for k, v in groups.items()}),
        ("total", "act_total", tgroups),
    ):
        for k, v in gdict.items():
            p, _, _ = fitpred(dev, test, ycol, [(k, v[1], v[2])], kind)
            disc[f"{kind}:{k}"] = dict(
                cv=round(v[0], 4), test_mae=round(float(np.abs(p - test[ycol]).mean()), 4)
            )
    final["disclosure_single_groups_on_test"] = disc
    res["final"] = final
    test[
        [
            "game_id",
            "season",
            "week",
            "pred_margin",
            "pred_total",
            "best_margin",
            "best_total",
            "spread_line",
            "total_line",
            "act_margin",
            "act_total",
        ]
    ].to_csv(f"{OUT}/best_test_preds.csv", index=False)
    Path(f"{OUT}/experiments.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
