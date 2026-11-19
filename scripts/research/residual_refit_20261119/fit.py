# ruff: noqa
"""Walk-forward refit of the qb/injury residual with roster departures + sign bounds (2026-11-19).

Same protocol as stats_improvement_20261021/live_residual_fit.py: base = frozen pregame joint
margins (bt_pregame_*.csv), target = actual margin - base, standardized ridge without
intercept, alpha tuned on 2019-2022 folds only, walk-forward annual refit (season S fit on
2017..S-1), final coefficients fit on 2017-2025, 2026 wk1-10 is the untouched holdout.
New: ``dep`` feature and coefficient upper bounds (``stats_residual.ABSENCE_UPPER_BOUNDS``),
solved as bounded least squares on the ridge-augmented system.
Inputs: rawfeats.pkl (live_residual_bt.py), depfeats.pkl (build_departures.py).
"""

import os, sys, json, math, pickle

sys.path.insert(0, os.environ.get("GBSV_SRC", "/workspace/resid_wt/src"))
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
from gbsv_nfl.models import stats_residual as R
from gbsv_nfl.models.stats_joint_coefs import CAL_COVER

C = os.environ.get("NFLVERSE_CACHE", "/workspace/feat1018/cache/")
B = pd.concat(
    [pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
    + [pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")]
)
g = pd.read_csv(C + "games.csv", low_memory=False)[
    [
        "game_id",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "spread_line",
        "home_spread_odds",
        "away_spread_odds",
        "home_moneyline",
        "away_moneyline",
    ]
]
D = B.merge(g, on="game_id").reset_index(drop=True)
rows = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "rawfeats.pkl", "rb"))
dep = pickle.load(open("depfeats.pkl", "rb"))
S = D.season.values
side = lambda k, j: [
    x
    for r in rows
    if D.season[r["i"]] <= 2022
    for x in (r["hq"][j] if k == "q" else r["htc"], r["aq"][j] if k == "q" else r["atc"])
    if x is not None
]
fill = {
    "qcp_side": float(np.median(side("q", 0))),
    "qepa_side": float(np.median(side("q", 1))),
    "tcp_side": float(np.median(side("t", 0))),
}
OLD = list(R.FEATURES)
FEATS = R.RESEARCH_FEATURES
X = np.zeros((len(D), len(FEATS)))
for r in rows:
    h, a = dep[r["i"]][0], dep[r["i"]][1]
    f = R.features(r["hq"], r["aq"], r["htc"], r["atc"], r["ha"], r["aa"], fill, h, a)
    X[r["i"]] = [f[k] for k in FEATS]
done = D.home_score.notna().values
m = (D.home_score - D.away_score).values
base = D.pred_margin.values
UB = np.array([R.ABSENCE_UPPER_BOUNDS.get(k, np.inf) for k in FEATS])


def fit(tr, a, cols, bounded):
    Xc = X[:, cols]
    mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-9
    Z, y = (Xc[tr] - mu) / sd, m[tr] - base[tr]
    A = np.vstack([Z, math.sqrt(a) * np.eye(len(cols))])
    yy = np.concatenate([y, np.zeros(len(cols))])
    ub = UB[cols] * sd if bounded else np.full(len(cols), np.inf)
    b = lsq_linear(A, yy, bounds=(np.full(len(cols), -np.inf), ub)).x
    return mu, sd, b


def walk(a, cols, bounded):
    p = base.copy()
    for y in range(2018, 2027):
        tr, te = (S >= 2017) & (S < y) & done, S == y
        mu, sd, b = fit(tr, a, cols, bounded)
        p[te] = base[te] + ((X[te][:, cols] - mu) / sd) @ b
    return p


def prod(coefs, cols):
    ks = [FEATS[j] for j in cols]
    mu = np.array([coefs["mu"][k] for k in ks])
    sd = np.array([coefs["sd"][k] for k in ks])
    b = np.array([coefs["beta"][k] for k in ks])
    return base + ((X[:, cols] - mu) / sd) @ b


def novig(p1, p2):
    q = lambda o: np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))
    a, b = q(p1), q(p2)
    return a / (a + b)


Phi = lambda z: 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
SD = float(CAL_COVER["sd"])
ll = lambda p, y: float(
    -np.mean(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))
)


def met(pm, msk):
    msk = msk & done
    out = {"n": int(msk.sum())}
    mm, pp = m[msk], pm[msk]
    out["margin_mae"] = round(float(np.abs(mm - pp).mean()), 4)
    out["winner_pct"] = round(float(((pp > 0) == (mm > 0)).mean()) * 100, 2)
    # home win: board's normal_public_margin probability vs no-vig moneyline
    w = msk & (m != 0) & ~np.isnan(D.home_moneyline.values)
    pw, yw = Phi(pm[w] / SD), (m[w] > 0).astype(float)
    pmkt = novig(D.home_moneyline.values[w], D.away_moneyline.values[w])
    out["win_n"] = int(w.sum())
    out["win_logloss"] = round(ll(pw, yw), 5)
    out["win_brier"] = round(float(((pw - yw) ** 2).mean()), 5)
    out["win_skill_vs_novig"] = round(1 - ll(pw, yw) / ll(pmkt, yw), 5)
    # ATS: nflverse spread_line = expected home margin; home covers if margin > spread_line
    c = msk & ~np.isnan(D.spread_line.values) & (m != D.spread_line.values)
    pc = 1 - Phi((D.spread_line.values[c] - pm[c]) / SD)
    yc = (m[c] > D.spread_line.values[c]).astype(float)
    out["ats_n"] = int(c.sum())
    out["ats_logloss"] = round(ll(pc, yc), 5)
    out["ats_brier"] = round(float(((pc - yc) ** 2).mean()), 5)
    out["ats_hit_pct"] = round(float(((pc > 0.5) == (yc == 1)).mean()) * 100, 2)
    return out


iold = [FEATS.index(k) for k in OLD]
inew = list(range(len(FEATS)))
tune = (S >= 2019) & (S <= 2022) & done
grid = (1, 10, 100, 1000, 3000)
a_old = min(grid, key=lambda a: np.abs(m[tune] - walk(a, iold, False)[tune]).mean())
a_new = min(grid, key=lambda a: np.abs(m[tune] - walk(a, inew, True)[tune]).mean())
P = {
    "frozen_base": base,
    "current_production_coefs": prod(R.COEFS_V1, iold),
    "walkforward_v1_unbounded": walk(a_old, iold, False),
    "walkforward_v2_dep_bounded": walk(a_new, inew, True),
    "walkforward_v1_bounded": walk(a_new, iold, True),
}
res = {"alpha": {"v1": a_old, "v2": a_new}}
for nm, msk in (("t23_25", (S >= 2023) & (S <= 2025)), ("h2026", S == 2026)):
    res[nm] = {k: met(v, msk) for k, v in P.items()}
    e = (np.abs(m - P["walkforward_v2_dep_bounded"]) - np.abs(m - P["walkforward_v1_unbounded"]))[
        msk & done
    ]
    res[nm]["paired_margin_v2_minus_v1_walkforward"] = (
        round(float(e.mean()), 4),
        round(float(e.std(ddof=1) / np.sqrt(len(e))), 4),
    )
mu, sd, b = fit((S >= 2017) & (S <= 2025) & done, a_new, inew, True)
coefs = {
    "alpha": a_new,
    "fit_rows": "2017-2025",
    "fill": fill,
    "mu": dict(zip(FEATS, map(float, mu))),
    "sd": dict(zip(FEATS, map(float, sd))),
    "beta": dict(zip(FEATS, map(float, b))),
}
res["coefs"] = coefs
res["raw_points_per_unit"] = {k: round(coefs["beta"][k] / coefs["sd"][k], 4) for k in FEATS}
res["upper_bounds_raw"] = {k: round(v, 4) for k, v in R.ABSENCE_UPPER_BOUNDS.items()}
mu1, sd1, b1 = fit((S >= 2017) & (S <= 2025) & done, a_old, iold, True)
res["v1_bounded_final_vs_production"] = {
    "max_abs_beta_diff": float(max(abs(b1[j] - R.COEFS_V1["beta"][k]) for j, k in enumerate(OLD))),
    "ol_raw_points_per_unit": round(float(b1[OLD.index("ol")] / sd1[OLD.index("ol")]), 4),
}
low = {}
for a in (1, 10, 100):
    mu_u, sd_u, b_u = fit((S >= 2017) & (S <= 2025) & done, a, iold, False)
    low[a] = round(float(b_u[OLD.index("ol")] / sd_u[OLD.index("ol")]), 4)
res["unbounded_ol_raw_points_per_unit_by_alpha"] = low
res["decision"] = (
    "dep model not deployed: walk-forward 2023-25 slightly worse than v1 (margin MAE, ATS/win "
    "log loss and Brier), 2026 holdout better by <0.003 MAE; dep coefficient ~0. Bounds kept: "
    "production v1 coefficients already satisfy them, so served margins are unchanged."
)
json.dump(res, open("refit_results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "coefs"}, indent=1))
