# ruff: noqa
# Live-code backtest for the qb/injury residual (docs/audits/STATS_IMPROVEMENT_2026-10-21.md).
import sys, pickle, json

sys.path.insert(0, "/workspace/nfl_gbsv_AZDO/src")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from gbsv_nfl.models import stats_residual as R

C = "/workspace/feat1018/cache/"
B = pd.concat(
    [pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
    + [pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")]
)
g = pd.read_csv(C + "games.csv", low_memory=False)[
    ["game_id", "home_team", "away_team", "home_score", "away_score"]
]
D = B.merge(g, on="game_id").reset_index(drop=True)
rows = pickle.load(open("rawfeats.pkl", "rb"))
S = D.season.values
tun = S <= 2022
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
print("qb matched", np.mean([r["hq"][2] > 0 for r in rows]), "fill", fill)
X = np.zeros((len(D), len(R.FEATURES)))
for r in rows:
    f = R.features(r["hq"], r["aq"], r["htc"], r["atc"], r["ha"], r["aa"], fill)
    X[r["i"]] = [f[k] for k in R.FEATURES]
done = D.home_score.notna().values
m = (D.home_score - D.away_score).values
t = (D.home_score + D.away_score).values
base = D.pred_margin.values


def fit(tr, a):
    mu = X[tr].mean(0)
    sd = X[tr].std(0) + 1e-9
    r = Ridge(alpha=a, fit_intercept=False).fit((X[tr] - mu) / sd, m[tr] - base[tr])
    return mu, sd, r.coef_


def walk(a):
    p = base.copy()
    for y in range(2018, 2027):
        tr = (S >= 2017) & (S < y) & done
        te = S == y
        mu, sd, b = fit(tr, a)
        p[te] = base[te] + ((X[te] - mu) / sd) @ b
    return p


best = min(
    (np.abs(m[msk] - walk(a)[msk]).mean(), a)
    for a in (1, 10, 100, 1000, 3000)
    for msk in [(S >= 2019) & (S <= 2022) & done]
)
a = best[1]
print("alpha", a)
P = walk(a)
A, Bc = 0.128357, -0.035295


def met(pm, msk):
    msk = msk & done
    w = np.where(m > 0, 1, np.where(m < 0, 0, 0.5))[msk]
    p = 1 / (1 + np.exp(-(A * pm[msk] + Bc)))
    return dict(
        n=int(msk.sum()),
        win=round(float(((pm[msk] > 0) == (m[msk] > 0)).mean()) * 100, 1),
        mae_m=round(float(np.abs(m[msk] - pm[msk]).mean()), 3),
        mae_t=round(float(np.abs(t[msk] - D.pred_total.values[msk]).mean()), 3),
        brier=round(float(((p - w) ** 2).mean()), 4),
    )


res = {}
for nm, msk in (("t23_25", (S >= 2023) & (S <= 2025)), ("h2026", S == 2026)):
    e = (np.abs(m - P) - np.abs(m - base))[msk & done]
    res[nm] = {
        "frozen": met(base, msk),
        "live_residual": met(P, msk),
        "paired_margin": (
            round(float(e.mean()), 3),
            round(float(e.std(ddof=1) / np.sqrt(len(e))), 3),
        ),
    }
print(json.dumps(res, indent=1))
mu, sd, b = fit((S >= 2017) & (S <= 2025) & done, a)
coefs = {
    "alpha": a,
    "fit_rows": "2017-2025",
    "fill": fill,
    "mu": dict(zip(R.FEATURES, map(float, mu))),
    "sd": dict(zip(R.FEATURES, map(float, sd))),
    "beta": dict(zip(R.FEATURES, map(float, b))),
}
json.dump({"results": res, "coefs": coefs}, open("live_bt.json", "w"), indent=1)
print(coefs["beta"])
