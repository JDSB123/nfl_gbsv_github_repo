"""Prediction-time player availability + projected starting QB features (walk-forward).

Everything for a target game uses only data before that game's week: snap counts and pbp from
prior team games, plus the target week's nflverse injury report (report status and practice
status are published before kickoff). The empirical P(miss) table uses target games <= 2022
only. Outputs go to OUT:
  avail_long.pkl   one row per (target team-game, candidate player): group, role, key, missed
  feat_avail.pkl   per game: expected/relative missing role and skill EPA by group, home/away
  feat_qbproj.pkl  per game: projected starter, P(play), QB value states, accuracy flags
  pmiss_table.json the P(miss) table (fit on <= 2022)
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "score_gap"))
from common import C

OUT = os.environ.get("AVAIL_OUT", "/workspace/scoregap_out/avail")
AL = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
SEASONS = range(2015, 2027)
WINDOW = 8
GROUP = {
    "RB": "RB",
    "FB": "RB",
    "WR": "WR",
    "TE": "TE",
    "T": "OL",
    "G": "OL",
    "C": "OL",
    "OL": "OL",
    "OT": "OL",
    "DE": "DL",
    "DT": "DL",
    "NT": "DL",
    "DL": "DL",
    "LB": "LB",
    "ILB": "LB",
    "OLB": "LB",
    "MLB": "LB",
    "CB": "CB",
    "DB": "CB",
    "S": "S",
    "FS": "S",
    "SS": "S",
    "SAF": "S",
}
OFFENSE = {"RB", "WR", "TE", "OL"}
PRACT = {
    "Did Not Participate In Practice": "DNP",
    "Limited Participation in Practice": "LP",
    "Full Participation in Practice": "FP",
}
OUT_STATUS = {"Out", "Doubtful"}


def team(t: str) -> str:
    return AL.get(t, t)


def load_games() -> pd.DataFrame:
    g = pd.read_csv(C + "games.csv", low_memory=False)
    g = g[g.game_type.isin(["REG", "WC", "DIV", "CON", "SB"]) & (g.season >= 2015)].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].map(team)
    order = sorted({(int(s), int(w)) for s, w in zip(g.season, g.week, strict=True)})
    wi = {k: i for i, k in enumerate(order)}
    g["wi"] = [wi[(int(s), int(w))] for s, w in zip(g.season, g.week, strict=True)]
    return g.sort_values(["wi", "game_id"])


def load_snaps(pfr2gsis: dict) -> dict[tuple[str, str], dict[str, tuple[str, float]]]:
    """(game_id, team) -> {player gsis: (group, unit share)}."""
    out: dict[tuple[str, str], dict[str, tuple[str, float]]] = {}
    for s in SEASONS:
        sn = pd.read_csv(C + f"snap_counts_{s}.csv")
        sn["grp"] = sn.position.map(GROUP)
        sn = sn[sn.grp.notna()]
        sn["share"] = np.where(sn.grp.isin(OFFENSE), sn.offense_pct, sn.defense_pct)
        sn["pid"] = sn.pfr_player_id.map(pfr2gsis).fillna("pfr:" + sn.pfr_player_id)
        for r in sn.itertuples():
            out.setdefault((r.game_id, team(r.team)), {})[r.pid] = (r.grp, float(r.share))
    return out


def load_pbp() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Skill-player scrimmage EPA per game (gsis) and QB dropback EPA per game."""
    sk, qb = [], []
    cols = [
        "game_id",
        "posteam",
        "play_type",
        "epa",
        "receiver_player_id",
        "rusher_player_id",
        "qb_dropback",
        "qb_epa",
        "id",
    ]
    for s in SEASONS:
        p = pd.read_csv(C + f"pbp_{s}.csv.gz", usecols=cols, low_memory=False)
        p = p[p.epa.notna()]
        p["posteam"] = p.posteam.map(lambda t: team(t) if isinstance(t, str) else t)
        rec = p[(p.play_type == "pass") & p.receiver_player_id.notna()]
        ru = p[(p.play_type == "run") & p.rusher_player_id.notna()]
        a = pd.concat([rec.assign(pid=rec.receiver_player_id), ru.assign(pid=ru.rusher_player_id)])
        sk.append(a.groupby(["game_id", "posteam", "pid"]).epa.sum().reset_index())
        d = p[(p.qb_dropback == 1) & p.qb_epa.notna() & p.id.notna()]
        qb.append(
            d.groupby(["game_id", "posteam", "id"])
            .agg(qb_epa=("qb_epa", "sum"), db=("qb_epa", "size"))
            .reset_index()
        )
        print("pbp", s, flush=True)
    return pd.concat(sk), pd.concat(qb)


def load_injuries() -> dict[tuple[int, int, str], dict[str, tuple[str, str, str]]]:
    """(season, week, team) -> {gsis: (report status, practice status, position)}."""
    out: dict = {}
    for s in SEASONS:
        i = pd.read_csv(C + f"injuries_{s}.csv")
        for r in i.itertuples():
            rs = r.report_status if isinstance(r.report_status, str) else "none"
            ps = (
                PRACT.get(r.practice_status, "none")
                if isinstance(r.practice_status, str)
                else "none"
            )
            out.setdefault((int(r.season), int(r.week), team(r.team)), {})[r.gsis_id] = (
                rs,
                ps,
                r.position,
            )
    return out


def main() -> None:
    Path(OUT).mkdir(parents=True, exist_ok=True)
    pl = pd.read_csv(C + "players.csv", low_memory=False, usecols=["gsis_id", "pfr_id"])
    pl = pl.dropna()
    snaps = load_snaps(dict(zip(pl.pfr_id, pl.gsis_id, strict=True)))
    inj = load_injuries()
    sk, qbg = load_pbp()
    skill = {(r.game_id, r.posteam, r.pid): r.epa for r in sk.itertuples()}
    qb_rows = {}
    for r in qbg.itertuples():
        qb_rows.setdefault((r.game_id, r.posteam), []).append((r.id, r.qb_epa, r.db))
    g = load_games()
    done = g[g.home_score.notna()]
    team_hist: dict[str, list] = {}  # team -> [(game_id, wi, starter id)] completed, in order
    long_rows, qrows = [], []
    for now, wk in g.groupby("wi", sort=True):
        for r in wk.itertuples():
            for side, tm, opp_starter in (
                ("h", r.home_team, r.home_qb_id),
                ("a", r.away_team, r.away_qb_id),
            ):
                hist = team_hist.get(tm, [])[-WINDOW:]
                rep = inj.get((int(r.season), int(r.week), tm), {})
                # ---- availability candidates
                shares: dict[str, list[float]] = {}
                grp: dict[str, str] = {}
                epa: dict[str, list[float]] = {}
                for gid, _, _ in hist:
                    gs = snaps.get((gid, tm), {})
                    for pid, (gr, _sh) in gs.items():
                        grp.setdefault(pid, gr)
                    for pid in set(grp) | set(gs):
                        shares.setdefault(pid, [])
                    for pid in shares:
                        sh = gs.get(pid, (None, 0.0))[1]
                        shares[pid].append(sh)
                        if sh > 0 and grp.get(pid) in {"RB", "WR", "TE"}:
                            epa.setdefault(pid, []).append(skill.get((gid, tm, pid), 0.0))
                cur = snaps.get((r.game_id, tm), {})
                for pid, sh in shares.items():
                    played = [x for x in sh if x > 0]
                    if not played:
                        continue
                    n_win = len(hist)
                    pad = [0.0] * (n_win - len(sh)) + sh  # players first seen mid-window
                    rs, ps, _ = rep.get(pid, ("none", "none", None))
                    long_rows.append(
                        dict(
                            game_id=r.game_id,
                            season=int(r.season),
                            week=int(r.week),
                            side=side,
                            pid=pid,
                            grp=grp[pid],
                            role=float(np.mean(played)),
                            miss_frac=1 - len(played) / n_win,
                            played_last=bool(pad[-1] > 0),
                            status=rs,
                            practice=ps,
                            epa_pg=float(np.sum(epa.get(pid, [])) / (len(epa.get(pid, [])) + 2)),
                            missed=None
                            if pd.isna(r.home_score)
                            else float(cur.get(pid, ("", 0.0))[1] <= 0),
                        )
                    )
                # ---- QB projection
                starters = [s for _, _, s in hist if isinstance(s, str)]
                last = starters[-1] if starters else None
                cnt = Counter(starters)
                primary = (
                    max(
                        cnt,
                        key=lambda k: (cnt[k], max(i for i, s in enumerate(starters) if s == k)),
                    )
                    if starters
                    else None
                )
                drop: Counter = Counter()
                for gid, _, _ in hist:
                    for qid, _, db in qb_rows.get((gid, tm), []):
                        drop[qid] += db
                qrep = {pid: v for pid, v in rep.items() if v[2] == "QB"}

                def is_out(q, qrep=qrep):
                    return q in qrep and qrep[q][0] in OUT_STATUS

                proj, rule = last, "last"
                if primary and primary != last and primary in qrep and not is_out(primary):
                    proj, rule = primary, "primary_returns"
                if proj and is_out(proj):
                    alts = [q for q, _ in drop.most_common() if q != proj and not is_out(q)]
                    if last and last != proj and not is_out(last):
                        alts = [last, *[a for a in alts if a != last]]
                    if alts:
                        proj, rule = alts[0], "out_replaced"
                backup = next(
                    (q for q, _ in drop.most_common() if q != proj and not is_out(q)), None
                )
                qst = qrep.get(proj, ("none", "none", "QB"))
                qrows.append(
                    dict(
                        game_id=r.game_id,
                        side=side,
                        season=int(r.season),
                        week=int(r.week),
                        wi=int(now),
                        last=last,
                        primary=primary,
                        proj=proj,
                        backup=backup,
                        rule=rule,
                        proj_status=qst[0],
                        proj_practice=qst[1],
                        actual=opp_starter,
                    )
                )
        for r in wk.itertuples():
            if pd.notna(r.home_score):
                for tm, s in ((r.home_team, r.home_qb_id), (r.away_team, r.away_qb_id)):
                    team_hist.setdefault(tm, []).append((r.game_id, now, s))
        if now % 20 == 0:
            print("week", now, flush=True)
    long = pd.DataFrame(long_rows)
    long.to_pickle(f"{OUT}/avail_long.pkl")
    q = pd.DataFrame(qrows)
    # QB value state per (QB, week idx): EWMA over the QB's own prior games, several halflives
    qg = qbg.merge(done[["game_id", "wi"]], on="game_id")
    qg = qg.sort_values("wi")
    hls = (4, 8, 16)
    need = {}
    for r in q.itertuples():
        for col in ("last", "proj", "backup", "actual"):
            v = getattr(r, col)
            if isinstance(v, str):
                need.setdefault(v, set()).add(r.wi)
    state: dict[tuple[str, int], tuple] = {}
    for qid, wis in need.items():
        rows = qg[qg.id == qid][["wi", "qb_epa", "db"]].to_numpy()
        for w in wis:
            vals = []
            prior = rows[rows[:, 0] < w]
            for h in hls:
                dcy = 0.5 ** (1 / h)
                se = sn = 0.0
                for _, e, n in prior:
                    se, sn = se * dcy + e, sn * dcy + n
                vals += [se, sn]
            state[(qid, w)] = tuple(vals)
    for col in ("last", "proj", "backup", "actual"):
        arr = np.array(
            [
                state.get((v, w), (0.0,) * 6) if isinstance(v, str) else (0.0,) * 6
                for v, w in zip(q[col], q.wi, strict=True)
            ]
        )
        for j, h in enumerate(hls):
            q[f"{col}_se{h}"], q[f"{col}_sn{h}"] = arr[:, 2 * j], arr[:, 2 * j + 1]
    q.to_pickle(f"{OUT}/feat_qbproj.pkl")
    # P(miss) table from target games <= 2022 only
    tr = long[(long.season <= 2022) & long.missed.notna()]
    tab = tr.groupby(["status", "practice", "played_last"]).missed.agg(["mean", "size"])
    tab = tab[tab["size"] >= 30]
    fallback = tr.groupby(["status", "played_last"]).missed.mean()
    table = {f"{a}|{b}|{int(c)}": float(m) for (a, b, c), m in tab["mean"].items()}
    fb = {f"{a}|{int(c)}": float(m) for (a, c), m in fallback.items()}
    Path(f"{OUT}/pmiss_table.json").write_text(
        json.dumps(
            {
                "table": table,
                "fallback": fb,
                "n": {k: int(v) for k, v in zip(table, tab["size"], strict=True)},
            },
            indent=1,
        )
    )

    def pm(r):
        k = f"{r.status}|{r.practice}|{int(r.played_last)}"
        return table.get(k, fb.get(f"{r.status}|{int(r.played_last)}", 0.5))

    long["pmiss"] = [pm(r) for r in long.itertuples()]
    long["exp"] = long.pmiss * long.role
    long["rel"] = long.exp - long.miss_frac * long.role
    long["exp_epa"] = long.pmiss * long.epa_pg
    long["rel_epa"] = (long.pmiss - long.miss_frac) * long.epa_pg
    agg = long.pivot_table(
        index="game_id",
        columns=["side", "grp"],
        values=["exp", "rel", "exp_epa", "rel_epa"],
        aggfunc="sum",
        fill_value=0.0,
    )
    agg.columns = [f"{v}_{g}_{s}" for v, s, g in agg.columns]
    agg.reset_index().to_pickle(f"{OUT}/feat_avail.pkl")
    print("done", len(long), len(q))


if __name__ == "__main__":
    main()
