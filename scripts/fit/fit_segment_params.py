"""Refit SEGMENT_PARAMS and the fittable part of SEGMENT_CALIBRATION (board_preview_segments).

Inputs:
  * the FG replay tables ``bt_<mode>_<season>.csv`` (2016-2025) from
    ``scripts/research/score_gap/backtest_joint.py`` (``pregame`` = point in time, primary)
  * nflverse ``pbp_<season>.csv.gz`` for 1Q/1H/FG outcomes
  * nflverse ``games.csv`` (coverage, final scores; FG closes for the calibration events only)

Run (see docs/evaluation/segment_qb_refit_2026-11-29/REPORT.md):
  uv run python scripts/fit/fit_segment_params.py --mode pregame --bt .cache/bt_pregame \
      --pbp-dir .cache/nflverse --games .cache/nflverse/games.csv \
      --params-out docs/evaluation/segment_qb_refit_2026-11-29/segment_params \
      --calibration-out docs/evaluation/segment_qb_refit_2026-11-29/segment_calibration

Each output directory is staged and swapped in whole (atomic publish). Production is unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gbsv_nfl.models import (
    joint_refit,
    refit_common,
    segment_calibration_refit,
    segment_params_refit,
)
from gbsv_nfl.pipeline import board_preview_segments as bps

SEASONS = tuple(range(2016, 2026))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bt", type=Path, required=True)
    ap.add_argument("--mode", required=True, choices=["pregame", "sched"])
    ap.add_argument("--pbp-dir", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--params-out", type=Path, required=True)
    ap.add_argument("--calibration-out", type=Path)
    ap.add_argument("--manifest", type=Path, help="nflverse manifest.json to publish alongside")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    replay, replay_sha = refit_common.load_replay(args.bt, args.mode, SEASONS)
    games = pd.read_csv(args.games, low_memory=False)
    coverage = joint_refit.validate_coverage(replay, games, SEASONS)
    pbp = {s: args.pbp_dir / f"pbp_{s}.csv.gz" for s in SEASONS}
    by_season = refit_common.load_segment_rows(pbp, workers=args.workers)
    rows = [r for s in SEASONS for r in by_season[s]]
    outcomes = refit_common.segment_outcomes(rows, games, SEASONS)
    frame = segment_params_refit.build_frame(replay, outcomes)
    inputs = {
        "backtest_mode": args.mode,
        "backtest_tables": replay_sha,
        "pbp_sha256": {p.name: refit_common.sha256_file(p) for p in pbp.values()},
        "games_csv_sha256": refit_common.sha256_file(args.games),
        "games_per_season": coverage,
    }
    copies = {"nflverse_manifest.json": args.manifest} if args.manifest else {}

    pconfig = segment_params_refit.ParamsConfig()
    params = segment_params_refit.refit(frame, pconfig)
    candidate = segment_params_refit.as_dict(params["train_fit"])
    refit_common.publish_dir(
        args.params_out,
        {
            "coefficients.json": {
                "model_id": f"segment_params_refit_2026_11_29_{args.mode}",
                "layout": "segment: [home share, away share, home sd, away sd, rho]",
                "SEGMENT_PARAMS": candidate,
                "all_seasons_fit": segment_params_refit.as_dict(params["all_seasons_fit"]),
            },
            "results.json": {
                "protocol": {
                    "train_seasons": list(pconfig.train_seasons),
                    "test_seasons": list(pconfig.test_seasons),
                    "prediction": "replayed served FG projection; home=(total+margin)/2",
                    "share": "ratio of means per side (FG fixed at 1)",
                    "sd": "sample sd of segment points - share x predicted FG points",
                    "rho": "Pearson correlation of home and away residuals",
                },
                "inputs": inputs,
                "metrics": params["metrics"],
                "param_diff_train_fit": segment_params_refit.param_diff(
                    params["train_fit"], pconfig.train_seasons
                ),
                "param_diff_all_seasons_fit": segment_params_refit.param_diff(
                    params["all_seasons_fit"], (*pconfig.train_seasons, *pconfig.test_seasons)
                ),
            },
        },
        copies,
    )
    print(json.dumps(params["metrics"], indent=2))

    if args.calibration_out is None:
        return
    cconfig = segment_calibration_refit.CalibrationConfig()
    keep = ["game_id", "spread_line", "total_line", "home_moneyline", "away_moneyline"]
    seasons = (*cconfig.fit_seasons, *cconfig.holdout_seasons)
    cal_frame = frame[frame["season"].isin(seasons)].merge(
        games.loc[:, keep], on="game_id", how="left", validate="one_to_one"
    )
    raw = segment_calibration_refit.raw_probabilities(cal_frame)
    cal = segment_calibration_refit.refit(raw, cconfig)
    refit_common.publish_dir(
        args.calibration_out,
        {
            "coefficients.json": {
                "model_id": f"segment_calibration_refit_2026_11_29_{args.mode}",
                "layout": "segment|market: [a, b] for sigmoid(a * logit(p_raw) + b)",
                "SEGMENT_CALIBRATION_partial": cal["coefficients"],
                "not_fit": sorted(cal["not_fit"]),
            },
            "results.json": {
                "protocol": {
                    "fit_seasons": list(cconfig.fit_seasons),
                    "holdout_seasons": list(cconfig.holdout_seasons),
                    "raw_probability": (
                        f"production Monte Carlo (_simulate/_cond, {bps.N_SIMS} draws) with the "
                        "committed SEGMENT_PARAMS on the replayed FG projection"
                    ),
                    "fit": "unpenalized logistic on logit(p_raw), slope clamped >= 0",
                    "team_total_line": "floor(share x FG-close-implied team score) + 0.5",
                    "moneyline_sample": "FG: games with nflverse closing moneylines; ties out",
                },
                "inputs": inputs
                | {
                    "missing_moneyline_games": int(
                        cal_frame[["home_moneyline", "away_moneyline"]].isna().any(axis=1).sum()
                    ),
                    "missing_line_games": int(
                        cal_frame[["spread_line", "total_line"]].isna().any(axis=1).sum()
                    ),
                },
                "cells": cal["cells"],
                "not_fit": cal["not_fit"],
            },
        },
        copies,
    )
    print(json.dumps(cal["cells"], indent=2))


if __name__ == "__main__":
    main()
