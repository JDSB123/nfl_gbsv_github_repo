"""Refit the stats_qb_adjust linear stacks (MARGIN_STACK, TOTAL_STACK) from the FG replay.

Inputs:
  * ``bt_<mode>_<season>.csv`` (2016-2025) from ``scripts/research/score_gap/backtest_joint.py``:
    per game, the base projection (stacked, v3_total) and QB inputs (qbadj_*) on data strictly
    before the game. ``pregame`` is point in time (primary); ``sched`` uses the actual starter
    and only reproduces the original research setup.
  * nflverse ``games.csv`` (final scores; closing lines for the market's own error only)

Run (see docs/evaluation/segment_qb_refit_2026-11-29/REPORT.md):
  uv run python scripts/fit/fit_qb_adjust.py --mode pregame --bt .cache/bt_pregame \
      --games .cache/nflverse/games.csv \
      --out docs/evaluation/segment_qb_refit_2026-11-29/qb_adjust/pregame

Also fits the stacks on out-of-fold joint-model bases (``joint_refit.refit``), unless --no-oof.
The output directory is staged and swapped in whole (atomic publish). Production is unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gbsv_nfl.models import joint_refit, qb_adjust_refit, refit_common

SEASONS = tuple(range(2016, 2026))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bt", type=Path, required=True)
    ap.add_argument("--mode", required=True, choices=["pregame", "sched"])
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, help="nflverse manifest.json to publish alongside")
    ap.add_argument("--no-oof", action="store_true", help="skip the out-of-fold base fit")
    args = ap.parse_args()

    replay, replay_sha = refit_common.load_replay(args.bt, args.mode, SEASONS)
    games = pd.read_csv(args.games, low_memory=False)
    coverage = joint_refit.validate_coverage(replay, games, SEASONS)
    frame = joint_refit.attach_outcomes(replay, games)
    config = qb_adjust_refit.QbAdjustConfig()

    oof = test_base = None
    if not args.no_oof:
        joint = joint_refit.refit(frame, joint_refit.RefitConfig())
        if tuple(joint.config.test_seasons) != config.test_seasons:
            raise SystemExit("joint refit and QB stack use different test seasons")
        oof = joint.oof.rename(columns={"cal_stacked": "oof_margin"})
        test_base = joint.test.rename(
            columns={"refit_stacked": "refit_margin", "refit_total": "refit_total"}
        )
    result = qb_adjust_refit.refit(frame, config, oof=oof, test_refit_base=test_base)

    margin, total = qb_adjust_refit.committed()
    fits = {"committed_base": result["committed_base"]}
    if "oof_base" in result:
        fits["oof_base"] = result["oof_base"]
    payload = {
        "protocol": {
            "train_seasons": list(config.train_seasons),
            "test_seasons": list(config.test_seasons),
            "fit": "OLS with intercept; margin ~ stacked + qb_value_diff, "
            "total ~ v3_total + qb_value_sum + backup_sum",
            "qb_value_hyperparameters": "production values, not re-searched (replay records "
            "only the production configuration)",
            "oof_base": "margin: nested walk-forward stacked 2019-22; total: OOF v3 2018-22 "
            "(joint_refit.refit); scored on 2023-25 with the refit joint base",
            "backtest_mode": args.mode,
        },
        "inputs": {
            "backtest_tables": replay_sha,
            "games_csv_sha256": refit_common.sha256_file(args.games),
            "games_per_season": coverage,
        },
        "committed": {"margin_stack": margin, "total_stack": total},
        "fits": fits,
        "committed_replay_parity_max_abs": result["committed_replay_parity"],
        "test_committed_base": result["test_committed_base"],
        "test_refit_base": result.get("test_refit_base"),
    }
    coefs = {
        "model_id": f"qb_value_v1_refit_2026_11_29_{args.mode}",
        "MARGIN_STACK": qb_adjust_refit.rounded(result["committed_base"]["margin_stack"]),
        "TOTAL_STACK": qb_adjust_refit.rounded(result["committed_base"]["total_stack"]),
    }
    if "oof_base" in result:
        coefs["oof_base"] = {
            "MARGIN_STACK": qb_adjust_refit.rounded(result["oof_base"]["margin_stack"]),
            "TOTAL_STACK": qb_adjust_refit.rounded(result["oof_base"]["total_stack"]),
        }
    copies = {"nflverse_manifest.json": args.manifest} if args.manifest else {}
    refit_common.publish_dir(
        args.out, {"coefficients.json": coefs, "results.json": payload}, copies
    )
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
