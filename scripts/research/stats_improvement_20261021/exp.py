# ruff: noqa: E731, SIM115, E402
# Research-only reproduction script for docs/audits/STATS_IMPROVEMENT_2026-10-21.md.
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge

D = pd.read_pickle("feats.pkl")
D = D[D.home_score.notna()].reset_index(drop=True)
D["m"] = D.home_score - D.away_score
D["t"] = D.home_score + D.away_score
z = lambda s: s.astype(float)


def nz(s):
    return s.fillna(s.median() if s.notna().any() else 0)


H = lambda c: D["h_" + c]
A = lambda c: D["a_" + c]
lowh = (D.h_qv_n.fillna(0) < 200).astype(float)
lowa = (D.a_qv_n.fillna(0) < 200).astype(float)
G = {
    "QB": {
        "m": pd.DataFrame(
            {
                "qcp": nz(H("qv_cp")) - nz(A("qv_cp")),
                "qepa": nz(H("qv_epa")) - nz(A("qv_epa")),
                "qlow": lowh - lowa,
                "tcp": nz(H("r_cpoe")) - nz(A("r_cpoe")),
            }
        ),
        "t": pd.DataFrame(
            {
                "qcp": nz(H("qv_cp")) + nz(A("qv_cp")),
                "qepa": nz(H("qv_epa")) + nz(A("qv_epa")),
                "qlow": lowh + lowa,
            }
        ),
    },
    "INJ": {
        "m": pd.DataFrame(
            {k: H("iv_" + k) - A("iv_" + k) for k in ("ol", "rec", "rb", "dl", "lb", "db")}
        ),
        "t": pd.DataFrame(
            {
                "off": sum(H("iv_" + k) + A("iv_" + k) for k in ("ol", "rec", "rb")),
                "def": sum(H("iv_" + k) + A("iv_" + k) for k in ("dl", "lb", "db")),
            }
        ),
    },
    "LINE": {
        "m": pd.DataFrame(
            {
                "prs": (nz(A("r_prs")) + nz(H("r_d_prs"))) - (nz(H("r_prs")) + nz(A("r_d_prs"))),
                "skr": (nz(A("r_skr")) + nz(H("r_d_skr"))) - (nz(H("r_skr")) + nz(A("r_d_skr"))),
                "stf": (nz(A("r_stf")) + nz(H("r_d_stf"))) - (nz(H("r_stf")) + nz(A("r_d_stf"))),
            }
        ),
        "t": pd.DataFrame(
            {
                "prs": nz(H("r_prs")) + nz(A("r_prs")) + nz(H("r_d_prs")) + nz(A("r_d_prs")),
                "skr": nz(H("r_skr")) + nz(A("r_skr")) + nz(H("r_d_skr")) + nz(A("r_d_skr")),
                "stf": nz(H("r_stf")) + nz(A("r_stf")) + nz(H("r_d_stf")) + nz(A("r_d_stf")),
            }
        ),
    },
}
COMP = {
    "m": [
        "pred_margin",
        "elo_c",
        "massey_c",
        "od_m_c",
        "po_m_c",
        "enet",
        "v4",
        "stacked",
        "qbadj_margin",
    ],
    "t": ["pred_total", "v1_total", "v3_total", "qbadj_total", "f_od_t", "f_po_t"],
}
FCOLS = [c for c in D.columns if c.startswith("f_")]
base = {"m": D.pred_margin.values, "t": D.pred_total.values}
act = {"m": D.m.values, "t": D.t.values}
S = D.season.values


def design(spec, tg):
    parts = []
    if "STACK" in spec:
        parts.append(D[COMP[tg]].fillna(0))
    if "F" in spec:
        parts.append(D[FCOLS].fillna(0))
    for g in ("QB", "INJ", "LINE"):
        if g in spec:
            parts.append(G[g][tg])
    return pd.concat(parts, axis=1).values.astype(float) if parts else None


def fit_predict(spec, tg, tr, te, alpha):
    """resid spec: frozen + ridge(no intercept) on extras; else ridge w/ intercept on target."""
    x = design(spec, tg)
    mu = x[tr].mean(0)
    sd = x[tr].std(0) + 1e-9
    Z = (x - mu) / sd
    if "RESID" in spec:
        r = Ridge(alpha=alpha, fit_intercept=False).fit(Z[tr], act[tg][tr] - base[tg][tr])
        return base[tg][te] + r.predict(Z[te])
    r = Ridge(alpha=alpha).fit(Z[tr], act[tg][tr])
    return r.predict(Z[te])


ALPHAS = (1, 10, 100, 1000, 3000)


def walk(spec, tg, alpha, first=2017):
    pred = np.full(len(D), np.nan)
    for y in range(2018, 2027):
        tr = (first <= S) & (y > S)
        te = y == S
        pred[te] = fit_predict(spec, tg, tr, te, alpha)
    return pred


def tune(spec, tg):
    best = None
    for a in ALPHAS:
        p = walk(spec, tg, a)
        msk = (S >= 2019) & (S <= 2022)
        e = np.abs(act[tg][msk] - p[msk]).mean()
        if best is None or e < best[0]:
            best = (e, a)
    return best[1]


def platt_fit(pm, y):
    return LogisticRegression(C=1e6).fit(pm.reshape(-1, 1), y)


def metrics(pm, pt, msk, prob):
    m = act["m"][msk]
    t = act["t"][msk]
    w = np.where(m > 0, 1, np.where(m < 0, 0, 0.5))
    p = prob[msk]
    # calibration: max bin error over 5 prob bins of the favored side
    fav = np.maximum(p, 1 - p)
    won = np.where(p >= 0.5, w, 1 - w)
    bins = pd.cut(fav, [0.5, 0.55, 0.6, 0.7, 0.8, 1.0], include_lowest=True)
    cal = (
        pd.DataFrame({"b": bins, "f": fav, "w": won})
        .groupby("b", observed=True)
        .agg(n=("f", "size"), pred=("f", "mean"), act=("w", "mean"))
    )
    ece = float((cal.n * (cal.pred - cal.act).abs()).sum() / cal.n.sum())
    return dict(
        n=int(msk.sum()),
        win=round(float(((pm[msk] > 0) == (m > 0)).mean()), 4),
        mae_m=round(float(np.abs(m - pm[msk]).mean()), 3),
        mae_t=round(float(np.abs(t - pt[msk]).mean()), 3),
        brier=round(float(((p - w) ** 2).mean()), 4),
        ece=round(ece, 4),
    )


from scipy.stats import norm

res = {}
preds = {}
T23 = (S >= 2023) & (S <= 2025)
T26 = S == 2026
TUNE = (S >= 2018) & (S <= 2022)
SPECS = [
    "FROZEN",
    "STACK",
    "F",
    "STACK+F",
    "RESID+QB",
    "RESID+INJ",
    "RESID+LINE",
    "RESID+QB+INJ+LINE",
    "STACK+QB+INJ+LINE",
]
for spec in SPECS:
    row = {}
    pm = {}
    for tg in ("m", "t"):
        if spec == "FROZEN":
            pm[tg] = base[tg].astype(float)
            row["alpha_" + tg] = None
        else:
            a = tune(spec, tg)
            row["alpha_" + tg] = a
            pm[tg] = walk(spec, tg, a)
            pm[tg] = np.where(np.isnan(pm[tg]), base[tg], pm[tg])
    # probabilities: raw normal (sigma 13.5) and Platt fit on <=2022 walk-forward preds (2018-22)
    raw = norm.cdf(pm["m"] / 13.5)
    yb = (act["m"] > 0).astype(int)
    fitm = TUNE & (act["m"] != 0)
    lr = platt_fit(pm["m"][fitm], yb[fitm])
    pl = lr.predict_proba(pm["m"].reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98).fit(
        pm["m"][fitm], yb[fitm]
    )
    ip = iso.predict(pm["m"])
    row["platt"] = [float(lr.coef_[0][0]), float(lr.intercept_[0])]
    for nm, msk in (("tune18_22", TUNE), ("t23_25", T23), ("h2026", T26)):
        row[nm] = {
            "raw": metrics(pm["m"], pm["t"], msk, raw),
            "platt": metrics(pm["m"], pm["t"], msk, pl),
            "iso": metrics(pm["m"], pm["t"], msk, ip),
        }
    res[spec] = row
    preds[spec] = (pm["m"], pm["t"], pl)
    print(
        spec,
        row["alpha_m"],
        row["alpha_t"],
        "|",
        {k: row[k]["platt"] for k in ("tune18_22", "t23_25", "h2026")},
        flush=True,
    )
# paired SE for 2026 / 2023-25 MAE deltas vs frozen
for spec in SPECS[1:]:
    d = {}
    for nm, msk in (("t23_25", T23), ("h2026", T26)):
        for i, tg in ((0, "m"), (1, "t")):
            e = np.abs(act[tg][msk] - preds[spec][i][msk]) - np.abs(act[tg][msk] - base[tg][msk])
            d[f"{nm}_{tg}"] = (
                round(float(e.mean()), 3),
                round(float(e.std(ddof=1) / np.sqrt(msk.sum())), 3),
            )
    res[spec]["paired"] = d
json.dump(res, open("results.json", "w"), indent=1)
out = D[["game_id", "season", "week", "m", "t"]].copy()
for spec in SPECS:
    out[spec + "_m"], out[spec + "_t"], out[spec + "_p"] = preds[spec]
out.to_csv("walkforward_preds.csv", index=False)
