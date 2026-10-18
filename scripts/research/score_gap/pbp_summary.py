"""Per-game and per-team-game pbp summaries (nflverse pbp): garbage-time split and pace.

garbage: the first play after which nflfastR (non-Vegas) home_wp never re-enters (0.05, 0.95).
Its score is the "decided" score; a game is "decided early" when that happens with >= 5:00 left,
and points after it are garbage-time points (diagnostic only, post-game).
pace (pre-game feature source): offensive plays (pass/run/qb_kneel/qb_spike excl.), neutral-script
seconds/play (wp 0.2-0.8, Q1-3), no-huddle rate, per team-game.
"""

from __future__ import annotations

import pandas as pd
from common import OUT, C

COLS = [
    "game_id",
    "season",
    "week",
    "posteam",
    "defteam",
    "home_team",
    "qtr",
    "play_type",
    "game_seconds_remaining",
    "total_home_score",
    "total_away_score",
    "home_wp",
    "wp",
    "no_huddle",
    "home_score",
    "away_score",
]


def main() -> None:
    games, teams = [], []
    for s in range(2015, 2027):
        p = pd.read_csv(C + f"pbp_{s}.csv.gz", usecols=lambda c: c in COLS, low_memory=False)
        p = p.sort_values(["game_id", "game_seconds_remaining"], ascending=[True, False])
        for gid, g in p.groupby("game_id", sort=False):
            fh, fa = g.home_score.iloc[0], g.away_score.iloc[0]
            wp = g.home_wp.to_numpy()
            live = ((wp > 0.05) & (wp < 0.95)).nonzero()[0]
            k = (live[-1] + 1) if len(live) else 0  # first play after which wp never returns
            if k < len(g):
                r = g.iloc[k]
                dh, da, sec = r.total_home_score, r.total_away_score, r.game_seconds_remaining
            else:
                dh, da, sec = fh, fa, 0.0
            games.append(
                dict(
                    game_id=gid,
                    decided_margin=dh - da,
                    decided_total=dh + da,
                    decided_sec_left=sec,
                    garbage=bool(sec >= 300),
                )
            )
        o = p[p.play_type.isin(["pass", "run"])].copy()
        o["t"] = o.game_seconds_remaining
        o["dt"] = o.groupby(["game_id"]).t.diff(-1)  # time to next scrimmage play
        neutral = o[(o.wp.between(0.2, 0.8)) & (o.qtr <= 3) & (o.dt.between(1, 60))]
        a = (
            o.groupby(["game_id", "season", "week", "posteam", "defteam"])
            .agg(plays=("play_type", "size"), nohud=("no_huddle", "mean"))
            .reset_index()
        )
        b = (
            neutral.groupby(["game_id", "posteam"])
            .agg(sec_play=("dt", "mean"), n_neutral=("dt", "size"))
            .reset_index()
        )
        teams.append(a.merge(b, on=["game_id", "posteam"], how="left"))
        print(s, flush=True)
    pd.DataFrame(games).to_csv(f"{OUT}/pbp_games.csv", index=False)
    pd.concat(teams).to_csv(f"{OUT}/pbp_team_games.csv", index=False)


if __name__ == "__main__":
    main()
