# ruff: noqa: B905, E741
# Research-only reproduction script for docs/audits/STATS_IMPROVEMENT_2026-10-21.md.
"""Build pregame team features (strictly prior data) for STATS_IMPROVEMENT_2026-10-21."""

import numpy as np
import pandas as pd

C = "/workspace/feat1018/cache/"
AL = {"STL": "LA", "SD": "LAC", "OAK": "LV"}
g = pd.read_csv(C + "games.csv", low_memory=False)
g = g[g.season >= 2015].copy()
for c in ("home_team", "away_team"):
    g[c] = g[c].replace(AL)
g["gameday"] = pd.to_datetime(g.gameday)
cols = [
    "game_id",
    "season",
    "week",
    "posteam",
    "defteam",
    "play_type",
    "epa",
    "cpoe",
    "qb_dropback",
    "sack",
    "qb_hit",
    "rush_attempt",
    "qb_scramble",
    "yards_gained",
    "passer_player_id",
    "receiver_player_id",
    "rusher_player_id",
    "pass_attempt",
]
P = []
for y in range(2015, 2027):
    p = pd.read_csv(C + f"pbp_{y}.csv.gz", low_memory=False, usecols=cols)
    P.append(p)
p = pd.concat(P)
p = p[p.posteam.notna()].copy()
p["posteam"] = p.posteam.replace(AL)
p["defteam"] = p.defteam.replace(AL)
db = p[p.qb_dropback == 1]
ru = p[(p.rush_attempt == 1) & (p.qb_scramble != 1) & (p.play_type == "run")]


def agg(gb):
    a = db.groupby(["game_id", gb]).agg(
        db=("qb_dropback", "sum"),
        sk=("sack", "sum"),
        hit=("qb_hit", "sum"),
        cpoe=("cpoe", "mean"),
        pepa=("epa", "mean"),
    )
    b = ru.groupby(["game_id", gb]).agg(
        ra=("rush_attempt", "sum"),
        stuff=("yards_gained", lambda s: (s <= 0).sum()),
        repa=("epa", "mean"),
    )
    x = a.join(b, how="outer").reset_index().rename(columns={gb: "team"})
    return x


off = agg("posteam")
dfn = agg("defteam")
dfn.columns = ["game_id", "team"] + ["d_" + c for c in dfn.columns[2:]]
tg = off.merge(dfn, on=["game_id", "team"], how="outer")
tg = tg.merge(pd.concat([g[["game_id", "season", "week", "gameday"]]]), on="game_id")
tg = tg.sort_values(["team", "gameday"])
# rates
tg["skr"] = tg.sk / tg.db
tg["prs"] = (tg.sk + tg.hit) / tg.db
tg["stf"] = tg.stuff / tg.ra
tg["d_skr"] = tg.d_sk / tg.d_db
tg["d_prs"] = (tg.d_sk + tg.d_hit) / tg.d_db
tg["d_stf"] = tg.d_stuff / tg.d_ra
R = ["skr", "prs", "stf", "d_skr", "d_prs", "d_stf", "cpoe", "pepa", "repa", "d_pepa", "d_repa"]
for c in R:
    tg["r_" + c] = tg.groupby("team")[c].transform(
        lambda s: s.shift(1).ewm(halflife=6, min_periods=1).mean()
    )
TG = tg.set_index(["game_id", "team"])[["r_" + c for c in R]]
# QB CPOE / pressure-to-sack for the passer (career rolling, across teams)
q = db[db.passer_player_id.notna()].merge(g[["game_id", "gameday"]], on="game_id")
qg = (
    q.groupby(["passer_player_id", "game_id", "gameday"])
    .agg(
        n=("qb_dropback", "sum"),
        cp=("cpoe", "mean"),
        epa=("epa", "mean"),
        sk=("sack", "sum"),
        hit=("qb_hit", "sum"),
    )
    .reset_index()
    .sort_values(["passer_player_id", "gameday"])
)
qg = qg[qg.n >= 10]
for c in ("cp", "epa"):
    qg["q_" + c] = qg.groupby("passer_player_id")[c].transform(
        lambda s: s.shift(1).ewm(halflife=8, min_periods=1).mean()
    )
qg["q_p2s"] = (
    qg.groupby("passer_player_id")
    .apply(
        lambda d: (
            d.sk.shift(1).rolling(16, min_periods=1).sum()
            / (d.sk + d.hit).shift(1).rolling(16, min_periods=1).sum().clip(lower=1)
        )
    )
    .reset_index(level=0, drop=True)
)
qg["q_n"] = qg.groupby("passer_player_id").n.transform(lambda s: s.shift(1).cumsum()).fillna(0)
# latest pre-game QB value: for target game use last value as of game date (asof)
qg = qg.sort_values("gameday")
pl = pd.read_csv(C + "players.csv", low_memory=False, usecols=["gsis_id", "display_name", "pfr_id"])
name2id = (
    pl.dropna(subset=["display_name"])
    .drop_duplicates("display_name")
    .set_index("display_name")
    .gsis_id
)
# post-game value per QB (incl. that game) for asof lookup
qg2 = qg.sort_values(["passer_player_id", "gameday"]).copy()
for c in ("cp", "epa"):
    qg2["v_" + c] = qg2.groupby("passer_player_id")[c].transform(
        lambda s: s.ewm(halflife=8, min_periods=1).mean()
    )
qg2["v_n"] = qg2.groupby("passer_player_id").n.cumsum()
# ---- injuries: value-weighted absences
pid = pl.dropna(subset=["pfr_id", "gsis_id"]).set_index("pfr_id").gsis_id
S = []
for y in range(2015, 2027):
    s = pd.read_csv(C + f"snap_counts_{y}.csv")
    S.append(s)
s = pd.concat(S)
s["team"] = s.team.replace(AL)
s["gsis"] = s.pfr_player_id.map(pid)
s = s.merge(g[["game_id", "gameday"]], on="game_id").sort_values(["gsis", "gameday"])
s["pct"] = np.maximum(s.offense_pct, s.defense_pct)
s["val"] = s.groupby("pfr_player_id").pct.transform(
    lambda x: x.shift(1).rolling(6, min_periods=1).mean()
)


# skill production share (receiver/rusher EPA share, trailing) from pbp
def grp(pos):
    pos = str(pos)
    if pos in ("T", "G", "C", "OL"):
        return "ol"
    if pos in ("WR", "TE"):
        return "rec"
    if pos in ("RB", "FB"):
        return "rb"
    if pos in ("DE", "DT", "NT", "DL"):
        return "dl"
    if pos in ("LB", "OLB", "ILB", "MLB"):
        return "lb"
    if pos in ("CB", "S", "SS", "FS", "DB"):
        return "db"
    return None


I = []
for y in range(2015, 2027):
    i = pd.read_csv(C + f"injuries_{y}.csv")
    I.append(i)
inj = pd.concat(I)
inj["team"] = inj.team.replace(AL)
inj = inj[inj.report_status.isin(["Out", "Doubtful"]) & (inj.position != "QB")]
inj["grp"] = inj.position.map(grp)
inj = inj[inj.grp.notna()]
# player value as of target week = last 'val' strictly before that game (merge_asof on date)
gw = g[["season", "week", "home_team", "away_team", "gameday", "game_id"]]
gwl = pd.concat(
    [
        gw.rename(columns={"home_team": "team"})[["season", "week", "team", "gameday", "game_id"]],
        gw.rename(columns={"away_team": "team"})[["season", "week", "team", "gameday", "game_id"]],
    ]
)
inj = inj.merge(gwl, on=["season", "week", "team"], how="inner")
sv = s[["gsis", "gameday", "pct"]].dropna().sort_values("gameday")
sv["v"] = sv.groupby("gsis").pct.transform(lambda x: x.rolling(6, min_periods=1).mean())
inj = inj.sort_values("gameday")
inj = pd.merge_asof(
    inj,
    sv[["gsis", "gameday", "v"]]
    .rename(columns={"gsis": "gsis_id", "gameday": "vd"})
    .sort_values("vd"),
    left_on="gameday",
    right_on="vd",
    by="gsis_id",
    allow_exact_matches=False,
)
inj["v"] = inj.v.fillna(0)
inj["cnt"] = 1.0
IV = inj.pivot_table(index=["game_id", "team"], columns="grp", values="v", aggfunc="sum").fillna(0)
IV.columns = ["iv_" + c for c in IV.columns]
IC = inj.groupby(["game_id", "team"]).cnt.sum().rename("ic")
IV = IV.join(IC, how="outer").fillna(0)
# ---- assemble per game
B = pd.concat(
    [pd.read_csv(f"/workspace/scoregap_out/bt_pregame_{y}.csv") for y in range(2017, 2026)]
    + [pd.read_csv("/workspace/feat1018/out/bt_pregame_2026.csv")]
)
out = B.merge(
    g[
        [
            "game_id",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "gameday",
            "spread_line",
            "total_line",
        ]
    ],
    on="game_id",
)


def side(df, t, cols):
    k = list(zip(out.game_id, out[t]))
    return df.reindex(k)[cols].values


for t, pre in (("home_team", "h_"), ("away_team", "a_")):
    v = side(TG, t, list(TG.columns))
    for j, c in enumerate(TG.columns):
        out[pre + c] = v[:, j]
    v = side(IV, t, list(IV.columns))
    for j, c in enumerate(IV.columns):
        out[pre + c] = np.nan_to_num(v[:, j])
# QB asof: use base csv blind starters qb_home/qb_away names
for t, pre in (("qb_home", "h_"), ("qb_away", "a_")):
    ids = out[t].map(name2id)
    tmp = (
        pd.DataFrame({"i": range(len(out)), "pid": ids, "gameday": out.gameday})
        .dropna(subset=["pid"])
        .sort_values("gameday")
    )
    m = pd.merge_asof(
        tmp,
        qg2[["passer_player_id", "gameday", "v_cp", "v_epa", "v_n"]]
        .rename(columns={"passer_player_id": "pid", "gameday": "qd"})
        .sort_values("qd"),
        left_on="gameday",
        right_on="qd",
        by="pid",
        allow_exact_matches=False,
    )
    for c in ("v_cp", "v_epa", "v_n"):
        arr = np.full(len(out), np.nan)
        arr[m.i.values] = m[c].values
        out[pre + "q" + c] = arr
    print(t, "qb matched", np.isfinite(out[pre + "qv_n"]).mean())
out.to_pickle("/workspace/stats1021/feats.pkl")
print(out.shape)
