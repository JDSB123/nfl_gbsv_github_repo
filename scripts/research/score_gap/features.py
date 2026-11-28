"""Pre-game candidate features for score-gap experiments (walk-forward; only weeks < target).

Outputs (OUT dir):
  feat_oppadj.pkl  opponent-adjusted EPA/SR ridge matchups per game for a config grid
                       (tau weeks decay, offseason gap in extra weeks, ridge lambda in plays)
  feat_pace.pkl    opp-adjusted plays ridge + neutral sec/play EWMA per game (tau grid)
  feat_qb.pkl      per game/side starter QB EWMA state (sum EPA, sum dropbacks) for a
                       halflife grid + primary-starter state, backup flag, career dropbacks
Starter = nflverse schedule QB id (production uses nflverse's projected starter).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from common import OUT, C

AL = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
SEASONS = range(2015, 2027)


def team_games() -> tuple[pd.DataFrame, pd.DataFrame]:
    tg, qg = [], []
    cols = [
        "game_id",
        "season",
        "week",
        "posteam",
        "defteam",
        "home_team",
        "play_type",
        "epa",
        "success",
        "pass",
        "rush",
        "qb_dropback",
        "qb_epa",
        "id",
        "season_type",
    ]
    for s in SEASONS:
        p = pd.read_csv(C + f"pbp_{s}.csv.gz", usecols=cols, low_memory=False)
        o = p[p.play_type.isin(["pass", "run"]) & p.epa.notna()].copy()
        for c in ("posteam", "defteam", "home_team"):
            o[c] = o[c].replace(AL)
        o["pass_epa"] = np.where(o["pass"] == 1, o.epa, 0.0)
        o["rush_epa"] = np.where(o["rush"] == 1, o.epa, 0.0)
        a = (
            o.groupby(["game_id", "season", "week", "posteam", "defteam", "home_team"])
            .agg(
                epa=("epa", "sum"),
                sr=("success", "sum"),
                plays=("epa", "size"),
                pass_epa=("pass_epa", "sum"),
                pass_n=("pass", "sum"),
                rush_epa=("rush_epa", "sum"),
                rush_n=("rush", "sum"),
            )
            .reset_index()
        )
        tg.append(a)
        d = p[(p.qb_dropback == 1) & p.qb_epa.notna() & p.id.notna()].copy()
        d["posteam"] = d.posteam.replace(AL)
        qg.append(
            d.groupby(["game_id", "season", "week", "posteam", "id"])
            .agg(qb_epa=("qb_epa", "sum"), db=("qb_epa", "size"))
            .reset_index()
        )
        print("pbp", s, flush=True)
    tg = pd.concat(tg, ignore_index=True)
    tg["is_home"] = (tg.posteam == tg.home_team).astype(float)
    return tg, pd.concat(qg, ignore_index=True)


def week_index(g: pd.DataFrame) -> dict[tuple[int, int], int]:
    order = sorted({(int(s), int(w)) for s, w in zip(g.season, g.week, strict=False)})
    return {k: i for i, k in enumerate(order)}


def ridge_week(rows: pd.DataFrame, teams: list[str], y: np.ndarray, w: np.ndarray, lam: float):
    idx = {t: i for i, t in enumerate(teams)}
    k = len(teams)
    n = len(rows)
    x = np.zeros((n, 2 * k + 2))
    x[np.arange(n), rows.posteam.map(idx).to_numpy()] = 1
    x[np.arange(n), k + rows.defteam.map(idx).to_numpy()] = 1
    x[:, 2 * k] = rows.is_home.to_numpy()
    x[:, 2 * k + 1] = 1
    pen = np.diag([lam] * (2 * k) + [1e-6, 1e-6])
    b = np.linalg.solve(x.T @ (x * w[:, None]) + pen, x.T @ (w * y))
    return {t: (b[idx[t]], b[k + idx[t]]) for t in teams}, b[2 * k], b[2 * k + 1]


def oppadj(tg: pd.DataFrame, g: pd.DataFrame, wi) -> pd.DataFrame:
    tg = tg.copy()
    tg["wi"] = [wi.get((int(s), int(w)), -1) for s, w in zip(tg.season, tg.week, strict=False)]
    tg = tg[tg.wi >= 0]
    grid = list(itertools.product([4, 8, 12, 20], [0, 8, 16], [300, 900, 2700]))
    out = []
    tgt = g[g.season >= 2017]
    teams = sorted(set(tg.posteam))
    for (s, w), gg in tgt.groupby(["season", "week"]):
        now = wi[(int(s), int(w))]
        r = tg[(tg.wi < now) & (tg.season >= s - 2)]
        age = (now - r.wi.to_numpy()).astype(float)
        off = (s - r.season.to_numpy()).astype(float)
        recs = {gid: {"game_id": gid} for gid in gg.game_id}
        for tau, gap, lam in grid:
            wt = np.exp(-(age + gap * off) / tau)
            for metric, num, den in (
                ("epa", "epa", "plays"),
                ("sr", "sr", "plays"),
                ("pass", "pass_epa", "pass_n"),
                ("rush", "rush_epa", "rush_n"),
            ):
                dn = r[den].to_numpy().astype(float)
                ok = dn > 0
                y = r[num].to_numpy()[ok] / dn[ok]
                rat, hfa, mu = ridge_week(r[ok], teams, y, wt[ok] * dn[ok], lam)
                for gid, h, a in zip(gg.game_id, gg.home_team, gg.away_team, strict=False):
                    hm = mu + rat[h][0] + rat[a][1] + hfa
                    am = mu + rat[a][0] + rat[h][1]
                    tag = f"{metric}_t{tau}_g{gap}_l{lam}"
                    recs[gid][f"{tag}_d"] = hm - am
                    recs[gid][f"{tag}_s"] = hm + am - 2 * mu
        out.extend(recs.values())
        print("oppadj", s, w, flush=True)
    return pd.DataFrame(out)


def pace(tg: pd.DataFrame, g: pd.DataFrame, wi) -> pd.DataFrame:
    tg = tg.copy()
    tg["wi"] = [wi.get((int(s), int(w)), -1) for s, w in zip(tg.season, tg.week, strict=False)]
    tg = tg[tg.wi >= 0]
    sp = pd.read_csv(f"{OUT}/pbp_team_games.csv")[["game_id", "posteam", "sec_play", "nohud"]]
    sp["posteam"] = sp.posteam.replace(AL)
    tg = tg.merge(sp, on=["game_id", "posteam"], how="left")
    teams = sorted(set(tg.posteam))
    out = []
    for (s, w), gg in g[g.season >= 2017].groupby(["season", "week"]):
        now = wi[(int(s), int(w))]
        r = tg[(tg.wi < now) & (tg.season >= s - 2)]
        age = (now - r.wi.to_numpy()).astype(float)
        off = (s - r.season.to_numpy()).astype(float)
        recs = {gid: {"game_id": gid} for gid in gg.game_id}
        for tau in (4, 8, 16):
            wt = np.exp(-(age + 8 * off) / tau)
            rat, hfa, mu = ridge_week(r, teams, r.plays.to_numpy().astype(float), wt, 3.0)
            ok = r.sec_play.notna().to_numpy()
            rs, _, _mus = ridge_week(r[ok], teams, r.sec_play.to_numpy()[ok], wt[ok], 3.0)
            rn, _, _mun = ridge_week(r[ok], teams, r.nohud.to_numpy()[ok], wt[ok], 3.0)
            for gid, h, a in zip(gg.game_id, gg.home_team, gg.away_team, strict=False):
                ph = mu + rat[h][0] + rat[a][1] + hfa
                pa = mu + rat[a][0] + rat[h][1]
                recs[gid][f"plays_t{tau}_s"] = ph + pa
                recs[gid][f"secplay_t{tau}_s"] = rs[h][0] + rs[a][1] + rs[a][0] + rs[h][1]
                recs[gid][f"nohud_t{tau}_s"] = rn[h][0] + rn[a][1] + rn[a][0] + rn[h][1]
        out.extend(recs.values())
    return pd.DataFrame(out)


def qb_state(qg: pd.DataFrame, g: pd.DataFrame, wi) -> pd.DataFrame:
    hls = (4, 8, 16, 32)
    qg = qg.copy()
    qg["wi"] = [wi.get((int(s), int(w)), -1) for s, w in zip(qg.season, qg.week, strict=False)]
    qg = qg[qg.wi >= 0].sort_values("wi")
    st: dict[str, dict] = {}
    team_starters: dict[str, list[str]] = {}
    starts: dict[str, int] = {}
    gs = g.copy()
    gs["wi"] = [wi[(int(s), int(w))] for s, w in zip(gs.season, gs.week, strict=False)]
    gs = gs.sort_values("wi")
    rows = []
    qi = 0
    qarr = qg.to_dict("records")
    weeks = sorted(gs.wi.unique())
    for now in weeks:
        while qi < len(qarr) and qarr[qi]["wi"] < now:  # absorb all QB games before this week
            q = qarr[qi]
            s = st.setdefault(q["id"], {h: [0.0, 0.0] for h in hls} | {"career": 0.0})
            for h in hls:
                dcy = 0.5 ** (1 / h)
                s[h][0] = s[h][0] * dcy + q["qb_epa"]
                s[h][1] = s[h][1] * dcy + q["db"]
            s["career"] += q["db"]
            qi += 1
        wk = gs[gs.wi == now]
        for r in wk.itertuples():
            rec = {"game_id": r.game_id}
            for side, team, qid in (
                ("h", r.home_team, r.home_qb_id),
                ("a", r.away_team, r.away_qb_id),
            ):
                team = AL.get(team, team)
                hist = team_starters.get(team, [])[-8:]
                primary = max(set(hist), key=hist.count) if hist else None
                s = st.get(qid, {h: [0.0, 0.0] for h in hls} | {"career": 0.0})
                p = st.get(primary, {h: [0.0, 0.0] for h in hls} | {"career": 0.0})
                for h in hls:
                    rec[f"q{side}_se{h}"], rec[f"q{side}_sn{h}"] = s[h]
                    rec[f"p{side}_se{h}"], rec[f"p{side}_sn{h}"] = p[h]
                rec[f"q{side}_career"] = s["career"]
                rec[f"q{side}_backup"] = float(
                    primary is not None and qid != primary and starts.get(qid, 0) < 8
                )
                rec[f"q{side}_new"] = float(primary is not None and qid != primary)
            rows.append(rec)
        for r in wk.itertuples():  # update starters after the week (results known)
            if pd.notna(r.home_score):
                for team, qid in ((r.home_team, r.home_qb_id), (r.away_team, r.away_qb_id)):
                    team_starters.setdefault(AL.get(team, team), []).append(qid)
                    starts[qid] = starts.get(qid, 0) + 1
    return pd.DataFrame(rows)


def main() -> None:
    raw = pd.read_csv(C + "games.csv", low_memory=False)
    raw = raw[raw.game_type.isin(["REG", "WC", "DIV", "CON", "SB"]) & (raw.season >= 2015)]
    for c in ("home_team", "away_team"):
        raw[c] = raw[c].replace(AL)
    wi = week_index(raw)
    tg, qg = team_games()
    tg.to_pickle(f"{OUT}/team_games.pkl")
    qb_state(qg, raw, wi).to_pickle(f"{OUT}/feat_qb.pkl")
    print("qb done", flush=True)
    pace(tg, raw, wi).to_pickle(f"{OUT}/feat_pace.pkl")
    print("pace done", flush=True)
    oppadj(tg, raw, wi).to_pickle(f"{OUT}/feat_oppadj.pkl")


if __name__ == "__main__":
    main()
