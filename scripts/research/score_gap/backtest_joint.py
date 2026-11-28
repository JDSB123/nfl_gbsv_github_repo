"""Walk-forward backtest of the FULL production joint path (stats_ensemble_v5_joint).

Calls the production ``stats_ensemble.predict`` one week at a time with exactly the inputs
board.py assembles (pbp team/QB/unit efficiency for S-2..S, QBR/NGS, snap+injury
availability, nflverse QB Out/Doubtful overrides), using only data strictly before the
target week. Records the final prediction plus every intermediate (v4, elastic net,
stacked margin, v3 total, QB-value adjust, joint features) so diagnostics/refits can be
done offline without re-running the model.

QB modes:
  sched  - target-week starter = nflverse schedule QB (in production this is nflverse's
           projected starter for the current week; historically it is the actual starter,
           so this is mildly optimistic for surprise QB changes).
  blind  - target-week starter unknown: last starter, replaced only if listed Out/Doubtful
           on that week's nflverse injury report (depth order proxied by recent dropbacks).
  pregame - blind + no target-game observed temp/wind. This is a conservative historical
           input set; replaying the current live weather path requires archived forecasts
           issued before each target kickoff, which this script does not load.

Usage: python backtest_joint.py SEASON --mode pregame --out OUTPUT_DIR
       python backtest_joint.py SEASON --check-inputs
Data: nflverse cache dir (NFLVERSE_CACHE, default /workspace/paper_trade/nflverse_cache).
Market lines are never inputs; they are joined only at evaluation time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from gbsv_nfl.models import stats_joint  # noqa: E402
from gbsv_nfl.models.stats_ensemble import GameRow, predict  # noqa: E402
from gbsv_nfl.models.stats_joint import JointInputs, nflverse_qb_out  # noqa: E402
from gbsv_nfl.providers.nflverse_injuries import normalize_injuries_csv  # noqa: E402
from gbsv_nfl.providers.nflverse_pbp_efficiency import aggregate_pbp_all  # noqa: E402
from gbsv_nfl.providers.nflverse_qb_context import (  # noqa: E402
    parse_depth_csv,
    parse_ngs_csv,
    parse_qbr_csv,
)
from gbsv_nfl.providers.nflverse_snap_counts import (  # noqa: E402
    parse_snap_counts_csv,
    team_availability,
)

C = os.environ.get("NFLVERSE_CACHE", "/workspace/paper_trade/nflverse_cache") + "/"
NV = os.environ.get("NFLVERSE_EXTRA", "/workspace/endpoint-verification/nfv") + "/"
DEPTH26 = os.environ.get("DEPTH_2026", "/workspace/prediction_board/extra/depth_2026.csv")
AL = {"STL": "LA", "SD": "LAC", "OAK": "LV"}


@dataclass(frozen=True)
class EloRow:  # GameRow + venue, for elo_v2 (PR 878) which reads ``venue`` via getattr
    game_id: str
    season: int
    week: int
    home: str
    away: str
    home_score: int | None
    away_score: int | None
    home_rest: int
    away_rest: int
    neutral: bool
    roof: str | None
    temp: float | None
    wind: float | None
    home_qb: str | None
    away_qb: str | None
    div_game: bool
    gameday: str | None
    venue: str | None
    home_qb_id: str | None
    away_qb_id: str | None

    @property
    def completed(self) -> bool:
        return self.home_score is not None and self.away_score is not None


def _s(v):
    return None if pd.isna(v) else v


def load_games() -> pd.DataFrame:
    g = pd.read_csv(C + "games.csv", low_memory=False)
    g = g[g.game_type.isin(["REG", "WC", "DIV", "CON", "SB"])].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(AL)
    return g


def row(g, blind: bool = False) -> GameRow:
    done = pd.notna(g.home_score) and pd.notna(g.result)
    return GameRow(
        g.game_id,
        int(g.season),
        int(g.week),
        g.home_team,
        g.away_team,
        int(g.home_score) if done else None,
        int(g.away_score) if done else None,
        int(g.home_rest) if pd.notna(g.home_rest) else 7,
        int(g.away_rest) if pd.notna(g.away_rest) else 7,
        g.location == "Neutral",
        _s(g.roof),
        _s(g.temp),
        _s(g.wind),
        None if blind else _s(g.home_qb_name),
        None if blind else _s(g.away_qb_name),
        bool(g.div_game == 1),
        _s(g.gameday),
        venue=_s(getattr(g, "stadium_id", None)),
        home_qb_id=None if blind else _s(getattr(g, "home_qb_id", None)),
        away_qb_id=None if blind else _s(getattr(g, "away_qb_id", None)),
    )


def elo_row(r: GameRow, venue) -> EloRow:
    return EloRow(
        **{f.name: getattr(r, f.name) for f in fields(EloRow) if f.name != "venue"}, venue=venue
    )


def depth_proxy(qb_eff, season: int, week: int) -> dict[str, tuple[str, ...]]:
    """Team -> QBs ordered by dropbacks before (season, week), within 26 compressed schedule
    weeks (season * 18 + week; about a season and a half). The long window keeps backups who
    have not played recently in the ranking; it is a depth-chart proxy for blind/pregame modes."""
    acc: dict[str, dict[str, float]] = {}
    for q in qb_eff:
        if (q.season, q.week) < (season, week) and (season - q.season) * 18 + week - q.week <= 26:
            t = AL.get(q.team, q.team)
            acc.setdefault(t, {})
            acc[t][q.passer] = acc[t].get(q.passer, 0.0) + q.dropbacks
    return {
        t: tuple(n for n, _ in sorted(v.items(), key=lambda kv: -kv[1])) for t, v in acc.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("season", type=int)
    ap.add_argument("--mode", default="sched", choices=["sched", "blind", "scores", "pregame"])
    ap.add_argument("--elo-v2-src", default=os.environ.get("ELO_V2_SRC", ""))
    ap.add_argument("--out", default="/workspace/scoregap_out")
    ap.add_argument("--check-inputs", action="store_true", help="Report local data availability")
    ap.add_argument("--max-week", type=int, help="Bound a diagnostic replay to early weeks")
    args = ap.parse_args()
    s, blind = args.season, args.mode in ("blind", "pregame")
    required = [
        C + "games.csv",
        *(C + f"pbp_{year}.csv.gz" for year in (s - 2, s - 1, s)),
        C + f"snap_counts_{s - 1}.csv",
        C + f"snap_counts_{s}.csv",
        C + f"injuries_{s}.csv",
        NV + "qbr_week_level.csv.gz",
        C + "ngs_passing.csv.gz",
    ]
    missing = [path for path in required if not Path(path).is_file()]
    if args.check_inputs or missing:
        print(
            json.dumps(
                {
                    "season": s,
                    "status": "UNAVAILABLE" if missing else "AVAILABLE",
                    "required_inputs": required,
                    "missing_inputs": missing,
                    "depth_2026_available": Path(DEPTH26).is_file(),
                    "forecast_replay_available": False,
                },
                indent=2,
            )
        )
        if missing:
            raise SystemExit(2)
        return
    if args.max_week is not None and args.max_week < 1:
        ap.error("--max-week must be positive")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    elo_v2 = None
    if args.elo_v2_src:  # PR 878 checkout's src dir; module is self-contained
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "elo_v2", Path(args.elo_v2_src) / "gbsv_nfl/models/elo.py"
        )
        elo_v2 = importlib.util.module_from_spec(spec)
        sys.modules["elo_v2"] = elo_v2
        spec.loader.exec_module(elo_v2)

    G = load_games()
    t0 = time.time()
    te, qe, un = [], [], []
    for yr in (s - 2, s - 1, s):
        a, b, c = aggregate_pbp_all(Path(C + f"pbp_{yr}.csv.gz").read_bytes())
        te += a
        qe += b
        un += c
    sn = [
        *parse_snap_counts_csv(Path(C + f"snap_counts_{s - 1}.csv").read_bytes()),
        *parse_snap_counts_csv(Path(C + f"snap_counts_{s}.csv").read_bytes()),
    ]
    ij = normalize_injuries_csv(Path(C + f"injuries_{s}.csv").read_bytes(), season=s)
    qbr = parse_qbr_csv(Path(NV + "qbr_week_level.csv.gz").read_bytes(), min_season=s - 2)
    ngs = parse_ngs_csv(Path(C + "ngs_passing.csv.gz").read_bytes(), min_season=s - 2)
    depth = (
        parse_depth_csv(Path(DEPTH26).read_bytes()) if s == 2026 and Path(DEPTH26).exists() else ()
    )
    print(s, "setup", round(time.time() - t0, 1), flush=True)
    venues = dict(zip(G.game_id, G.stadium_id, strict=False))
    out = []
    for w in sorted(G[(G.season == s) & G.result.notna()].week.unique()):
        if args.max_week is not None and w > args.max_week:
            continue
        hist_df = G[(G.season >= s - 2) & ((G.season < s) | ((G.season == s) & (G.week < w)))]
        hist = [row(g) for g in hist_df.itertuples()]
        tdf = G[(G.season == s) & (G.week == w) & G.result.notna()]
        tg = [row(g, blind) for g in tdf.itertuples()]
        if args.mode == "pregame":  # no archived pre-kickoff forecasts loaded by this replay
            tg = [replace(t, temp=None, wind=None) for t in tg]
        qb_out = nflverse_qb_out(ij, season=s, week=w)
        dq = depth_proxy(qe, s, w)
        av = {
            (t.game_id, tm): team_availability(sn, ij, team=tm, season=s, week=w)
            for t in tg
            for tm in (t.home, t.away)
        }
        J = JointInputs(units=un, qbr=qbr, ngs=ngs, depth=depth, qb_out=qb_out, depth_qbs=dq)
        if args.mode == "scores":  # scores-only path (what the original 10.23/10.44 used)
            P = predict(tg, hist, sims=1)
        else:
            P = predict(tg, hist, sims=1, team_eff=te, qb_eff=qe, availability=av, joint=J)
        ev = {}
        if elo_v2 is not None:
            eh = [elo_row(r, _s(venues.get(r.game_id))) for r in hist]
            et = [elo_row(r, _s(venues.get(r.game_id))) for r in tg]
            tflags, hflags = stats_joint.qb_change_flags(eh, et)
            m = elo_v2.fit(eh, hflags, schedule=et)
            ev = {
                r.game_id: m.project(r, tflags.get(r.game_id, (0, 0))).home_spread_points
                for r in et
            }
        for p in P:
            j = p["components"].get("joint") or {}
            rec = dict(
                game_id=p["game_id"],
                season=s,
                week=int(w),
                mode=args.mode,
                model_id=p["model_id"],
                qb_identity_version=j.get("qb_identity_version"),
                coefficient_validation=j.get("coefficient_validation"),
                total_recal_status=(j.get("total_recal") or {}).get("status"),
                pred_margin=p["ensemble"]["home_margin"],
                pred_total=p["ensemble"]["total"],
                elo_c=p["components"]["elo"]["home_margin"],
                massey_c=p["components"]["massey"]["home_margin"],
                od_m_c=p["components"]["offdef_ridge"]["home_margin"],
                po_m_c=p["components"]["poisson_glm"]["home_margin"],
                v1_total=p["components"]["poisson"]["total"],
                enet=j.get("elastic_net_margin"),
                v4=j.get("v4_margin"),
                stacked=j.get("stacked_margin"),
                v3_total=j.get("v3_total"),
                qb_home=(j.get("qb_names") or [None, None])[0],
                qb_away=(j.get("qb_names") or [None, None])[1],
                qb_override="; ".join(j.get("qb_overrides") or []),
                elo_v2=ev.get(p["game_id"]),
            )
            for k, v in (j.get("qb_adjust") or {}).items():
                if k not in ("model_id",):
                    rec[f"qbadj_{k}"] = v
            for k, v in (j.get("features") or {}).items():
                rec[f"f_{k}"] = v
            out.append(rec)
        print(s, w, len(P), round(time.time() - t0, 1), flush=True)
    # Publish atomically (unique temp file + rename) so an interrupted or concurrent run never
    # leaves a readable partial table behind.
    final = Path(args.out) / f"bt_{args.mode}_{s}.csv"
    tmp = final.with_name(f".{final.name}.{os.getpid()}.tmp")
    pd.DataFrame(out).to_csv(tmp, index=False)
    os.replace(tmp, final)


if __name__ == "__main__":
    main()
