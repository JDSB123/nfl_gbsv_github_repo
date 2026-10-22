# ruff: noqa
# Candidate features on top of stats_ensemble_v5_joint + live qb/injury residual (production).
import sys, pickle, json
sys.path.insert(0, "/workspace/nfl_gbsv_AZDO/src")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from gbsv_nfl.models import stats_residual as R
C = "/workspace/feat1018/cache/"
B = pd.concat([pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
              + [pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")])
G = pd.read_csv(C + "games.csv", low_memory=False)
D = B.merge(G[["game_id","home_team","away_team","home_score","away_score","gameday"]], on="game_id").reset_index(drop=True)
rows = pickle.load(open("/workspace/stats1021/live/rawfeats.pkl", "rb"))
S = D.season.values
side = lambda k, j: [x for r in rows if D.season[r["i"]] <= 2022
    for x in (r["hq"][j] if k == "q" else r["htc"], r["aq"][j] if k == "q" else r["atc"]) if x is not None]
fill = {"qcp_side": float(np.median(side("q", 0))), "qepa_side": float(np.median(side("q", 1))), "tcp_side": float(np.median(side("t", 0)))}
XR = np.zeros((len(D), len(R.FEATURES)))
for r in rows:
    f = R.features(r["hq"], r["aq"], r["htc"], r["atc"], r["ha"], r["aa"], fill)
    XR[r["i"]] = [f[k] for k in R.FEATURES]
done = D.home_score.notna().values
m = (D.home_score - D.away_score).values; t = (D.home_score + D.away_score).values
base = D.pred_margin.values; tbase = D.pred_total.values

# ---- candidate features (prior-only) ----
tg = pd.read_csv("team_game.csv")
tg = tg.merge(G[["game_id","gameday"]], on="game_id")
tg["d3"] = tg.third_down_converted + tg.third_down_failed; tg["d4"] = tg.fourth_down_converted + tg.fourth_down_failed
pre = tg[tg.season <= 2016]
LG = {"rz": pre.rztd.sum()/pre.trip.sum(), "d3": pre.third_down_converted.sum()/pre.d3.sum(), "d4": pre.fourth_down_converted.sum()/pre.d4.sum()}
K = {"rz": 20, "d3": 50, "d4": 15}; L = 16
num = {"rz": ("rztd","trip"), "d3": ("third_down_converted","d3"), "d4": ("fourth_down_converted","d4")}
def prior(team_col):
    x = tg.sort_values("gameday").copy()
    for k,(a,n) in num.items():
        for c in (a,n):
            x[f"{k}_{c}"] = x.groupby(team_col)[c].transform(lambda s: s.shift(1).rolling(L, min_periods=1).sum()).fillna(0)
        x[k] = (x[f"{k}_{a}"] + K[k]*LG[k]) / (x[f"{k}_{n}"] + K[k]) - LG[k]
    return x.set_index(["game_id", team_col])[list(num)]
OFF = prior("posteam"); DEF = prior("defteam")
def get(T, gid, team):
    try: return T.loc[(gid, team)].values
    except KeyError: return np.zeros(3)
hadv = np.array([get(OFF,g,h) + get(DEF,g,a) for g,h,a in zip(D.game_id,D.home_team,D.away_team)])
aadv = np.array([get(OFF,g,a) + get(DEF,g,h) for g,h,a in zip(D.game_id,D.home_team,D.away_team)])
CM = hadv - aadv; CT = hadv + aadv   # columns rz, d3, d4
GG = G[G.home_score.notna()][["gameday","season","home_team","away_team","home_score","away_score"]]
h2h = np.zeros(len(D))
for i,(gd,s,h,a) in enumerate(zip(D.gameday,D.season,D.home_team,D.away_team)):
    p = GG[(GG.gameday < gd) & (GG.season >= s-6) & (((GG.home_team==h)&(GG.away_team==a))|((GG.home_team==a)&(GG.away_team==h)))]
    adj = np.where(p.home_team==h, (p.home_score-p.away_score)-1.5, (p.away_score-p.home_score)+1.5)
    h2h[i] = adj.sum()/(len(adj)+4)
CANDS = {"rz": [0], "d3": [1], "d4": [2], "h2h": [], "all": [0,1,2]}

def walk(X, y, b0, a):
    p = b0.copy()
    for yr in range(2018, 2027):
        tr = (S < yr) & done; te = S == yr
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
        r = Ridge(alpha=a, fit_intercept=False).fit((X[tr]-mu)/sd, y[tr]-b0[tr])
        p[te] = b0[te] + ((X[te]-mu)/sd) @ r.coef_
    return p
def tune(X, y, b0):
    msk = (S >= 2019) & (S <= 2022) & done
    return min((np.abs(y[msk]-walk(X,y,b0,a)[msk]).mean(), a) for a in (10,100,300,1000,3000,10000))[1]
A, Bc = 0.128357, -0.035295
def met(pm, pt, msk):
    msk = msk & done
    w = np.where(m > 0, 1, np.where(m < 0, 0, 0.5))[msk]
    p = 1/(1+np.exp(-(A*pm[msk]+Bc)))
    bins = np.clip((p*10).astype(int), 0, 9)
    ece = sum(abs(p[bins==b].mean()-w[bins==b].mean())*(bins==b).sum() for b in range(10) if (bins==b).any())/len(p)
    return dict(n=int(msk.sum()), win=round(float(((pm[msk]>0)==(m[msk]>0)).mean())*100,1),
        mae_m=round(float(np.abs(m[msk]-pm[msk]).mean()),3), mae_t=round(float(np.abs(t[msk]-pt[msk]).mean()),3),
        brier=round(float(((p-w)**2).mean()),4), ece=round(float(ece),4))
aR = tune(XR, m, base); PROD = walk(XR, m, base, aR)
res = {"alpha_prod": aR}
def report(nm, pm, pt, extra):
    out = {"alpha": extra}
    for w, msk in (("t23_25", (S>=2023)&(S<=2025)), ("h2026", S==2026)):
        em = (np.abs(m-pm)-np.abs(m-PROD))[msk&done]; et = (np.abs(t-pt)-np.abs(t-tbase))[msk&done]
        out[w] = {**met(pm, pt, msk), "d_mae_m": [round(float(em.mean()),3), round(float(em.std(ddof=1)/np.sqrt(len(em))),3)],
                  "d_mae_t": [round(float(et.mean()),3), round(float(et.std(ddof=1)/np.sqrt(len(et))),3)]}
    res[nm] = out; print(nm, json.dumps(out), flush=True)
report("production", PROD, tbase, aR)
for nm, idx in CANDS.items():
    xm = [CM[:, idx]] + ([h2h[:, None]] if nm in ("h2h", "all") else [])
    X = np.hstack([XR] + xm); a = tune(X, m, base); pm = walk(X, m, base, a)
    if idx:
        Xt = CT[:, idx]; at = tune(Xt, t, tbase); pt = walk(Xt, t, tbase, at)
    else: pt, at = tbase, None
    report(nm, pm, pt, [a, at])
json.dump(res, open("results.json", "w"), indent=1)
