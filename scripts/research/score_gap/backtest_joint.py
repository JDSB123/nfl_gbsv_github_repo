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

The replay itself lives in ``gbsv_nfl.models.pit_replay`` (shared with the scheduled refit
job); this script is its research CLI (``--check-inputs``, ``--elo-v2-src``).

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
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from gbsv_nfl.models import pit_replay, stats_joint  # noqa: E402
from gbsv_nfl.models.pit_replay import depth_proxy  # noqa: E402,F401
from gbsv_nfl.models.pit_replay import game_row as row  # noqa: E402,F401
from gbsv_nfl.models.stats_ensemble import GameRow  # noqa: E402

C = os.environ.get("NFLVERSE_CACHE", "/workspace/paper_trade/nflverse_cache") + "/"
NV = os.environ.get("NFLVERSE_EXTRA", "/workspace/endpoint-verification/nfv") + "/"
DEPTH26 = os.environ.get("DEPTH_2026", "/workspace/prediction_board/extra/depth_2026.csv")
AL = pit_replay.TEAM_ALIASES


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


def elo_row(r: GameRow, venue) -> EloRow:
    return EloRow(
        **{f.name: getattr(r, f.name) for f in fields(EloRow) if f.name != "venue"}, venue=venue
    )


def load_games() -> pd.DataFrame:
    return pit_replay.load_games(Path(C + "games.csv"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("season", type=int)
    ap.add_argument("--mode", default="sched", choices=["sched", "blind", "scores", "pregame"])
    ap.add_argument("--elo-v2-src", default=os.environ.get("ELO_V2_SRC", ""))
    ap.add_argument("--out", default="/workspace/scoregap_out")
    ap.add_argument("--check-inputs", action="store_true", help="Report local data availability")
    ap.add_argument("--max-week", type=int, help="Bound a diagnostic replay to early weeks")
    args = ap.parse_args()
    s = args.season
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

    extra_fn = None
    if elo_v2 is not None:

        def extra_fn(hist, tg, venues):
            eh = [elo_row(r, pit_replay._s(venues.get(r.game_id))) for r in hist]
            et = [elo_row(r, pit_replay._s(venues.get(r.game_id))) for r in tg]
            tflags, hflags = stats_joint.qb_change_flags(eh, et)
            m = elo_v2.fit(eh, hflags, schedule=et)
            return {
                r.game_id: m.project(r, tflags.get(r.game_id, (0, 0))).home_spread_points
                for r in et
            }

    t0 = time.time()
    frame = pit_replay.replay_season(
        s,
        mode=args.mode,
        cache=Path(C),
        extra=Path(NV),
        depth_2026=Path(DEPTH26),
        max_week=args.max_week,
        extra_fn=extra_fn,
        log=lambda msg: print(msg, round(time.time() - t0, 1), flush=True),
    )
    # Publish atomically (unique temp file + rename) so an interrupted or concurrent run never
    # leaves a readable partial table behind.
    pit_replay.write_atomic_csv(frame, Path(args.out) / f"bt_{args.mode}_{s}.csv")


if __name__ == "__main__":
    main()
