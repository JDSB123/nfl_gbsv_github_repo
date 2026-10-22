# ruff: noqa
# Live-code backtest of gbsv_nfl.models.stats_rz_total (totals residual).
import sys, pickle, json
sys.path.insert(0, "/workspace/nfl_gbsv_AZDO/src")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from gbsv_nfl.models import stats_rz_total as Z
C = "/workspace/feat1018/cache/"
B = pd.concat([pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
              + [pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")])
G = pd.read_csv(C + "games.csv", low_memory=False)
D = B.merge(G[["game_id","home_team","away_team","home_score","away_score"]], on="game_id").reset_index(drop=True)
U = pickle.load(open("units.pkl", "rb"))
LEAGUE = sum((u.rz_td or 0) * u.rz_drives for y in (2015, 2016) for u in U[y]) / sum(u.rz_drives for y in (2015, 2016) for u in U[y])
x = np.zeros(len(D))
for (S, wk), grp in D.groupby(["season", "week"]):
    units = [u for y in (S-2, S-1, S) for u in U.get(y, [])]
    off, dfn = Z.team_rates(units, int(S), int(wk))
    for i, r in grp.iterrows():
        x[i] = Z.feature(off, dfn, r.home_team, r.away_team, LEAGUE)
S = D.season.values; done = D.home_score.notna().values
t = (D.home_score + D.away_score).values; tb = D.pred_total.values
def fit(tr, a):
    mu, sd = x[tr].mean(), x[tr].std() + 1e-9
    b = Ridge(alpha=a, fit_intercept=False).fit(((x[tr]-mu)/sd)[:, None], t[tr]-tb[tr]).coef_[0]
    return mu, sd, b
def walk(a):
    p = tb.copy()
    for y in range(2018, 2027):
        mu, sd, b = fit((S < y) & done, a); te = S == y
        p[te] = tb[te] + b*(x[te]-mu)/sd
    return p
msk = (S>=2019)&(S<=2022)&done
a = min((np.abs(t[msk]-walk(a)[msk]).mean(), a) for a in (1,10,100,300,1000,3000,10000,30000,100000))[1]
P = walk(a); res = {"alpha": a, "league": LEAGUE}
for nm, w in (("t23_25", (S>=2023)&(S<=2025)), ("h2026", S==2026)):
    w = w & done; e = np.abs(t-P)[w]-np.abs(t-tb)[w]
    res[nm] = {"n": int(w.sum()), "mae_t_prod": round(float(np.abs(t-tb)[w].mean()),3), "mae_t_new": round(float(np.abs(t-P)[w].mean()),3),
               "d": [round(float(e.mean()),3), round(float(e.std(ddof=1)/np.sqrt(len(e))),3)],
               "bias_prod": round(float((tb-t)[w].mean()),3), "bias_new": round(float((P-t)[w].mean()),3)}
mu, sd, b = fit((S <= 2025) & done, a)
res["coefs"] = {"alpha": a, "fit_rows": "2017-2025", "league": LEAGUE, "mu": float(mu), "sd": float(sd), "beta": float(b)}
print(json.dumps(res, indent=1)); json.dump(res, open("rz_live.json", "w"), indent=1)
