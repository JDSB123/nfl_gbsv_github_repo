"""Refit the stats_joint_v1 coefficients (v4, elastic net, stack, v3 total, Platt slopes).

Inputs:
  * the per-season feature tables written by
    ``scripts/research/score_gap/backtest_joint.py SEASON --mode sched --out BT_DIR``
  * nflverse ``games.csv`` (final scores and closing lines, joined for calibration and
    evaluation only)

Run (see docs/evaluation/joint_refit_2026-11-28/REPORT.md for the full pipeline):
  uv run python scripts/fit/fit_joint.py --bt .cache/bt --games .cache/nflverse/games.csv \
      --out docs/evaluation/joint_refit_2026-11-28
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from gbsv_nfl.models import joint_refit


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bt", type=Path, required=True, help="dir with bt_sched_<season>.csv")
    ap.add_argument("--games", type=Path, required=True, help="nflverse games.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", default="sched")
    args = ap.parse_args()

    config = joint_refit.RefitConfig()
    seasons = sorted({*config.train_seasons, *config.test_seasons})
    paths = [args.bt / f"bt_{args.mode}_{season}.csv" for season in seasons]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"missing backtest tables: {missing}")
    features = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    versions = sorted(features["qb_identity_version"].dropna().unique())
    model_ids = sorted(features["model_id"].dropna().unique())
    if model_ids != ["stats_ensemble_v5_joint"]:
        raise SystemExit(f"backtest rows are not all on the joint path: {model_ids}")

    games = pd.read_csv(args.games, low_memory=False)
    frame = joint_refit.attach_outcomes(features, games)
    unmatched = int(frame["result"].isna().sum())
    result = joint_refit.refit(frame, config)

    refit = joint_refit.coefficients(result)
    committed = joint_refit.committed_coefficients()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "coefficients.json").write_text(
        json.dumps({"model_id": "stats_joint_v1_refit_2026_11_28", "coefficients": refit}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    payload = {
        "protocol": {
            "train_seasons": list(config.train_seasons),
            "fold_seasons": list(config.fold_seasons),
            "test_seasons": list(config.test_seasons),
            "enet": {"alpha": config.enet_alpha, "l1_ratio": config.enet_l1_ratio},
            "v4_ridge_alpha": config.v4_alpha,
            "stack_ridge_alpha": config.stack_alpha,
            "total_ridge_alpha": config.total_alpha,
            "calibration": "slope-only Platt on 2018-22 OOF served edges vs close, no pushes",
            "backtest_mode": args.mode,
        },
        "inputs": {
            "backtest_tables": {p.name: _sha256(p) for p in paths},
            "games_csv_sha256": _sha256(args.games),
            "qb_identity_versions": versions,
            "rows": len(features),
            "rows_without_outcome": unmatched,
            "enet_candidate_features": list(result.enet_features),
        },
        "metrics": result.metrics,
        "coefficient_diff": joint_refit.coefficient_diff(refit, committed),
    }
    (args.out / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()
