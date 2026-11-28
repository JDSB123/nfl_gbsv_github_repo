"""Refit the stats_joint_v1 coefficients (v4, elastic net, stack, v3 total, Platt slopes).

Inputs:
  * the per-season feature tables written by
    ``scripts/research/score_gap/backtest_joint.py SEASON --mode MODE --out BT_DIR``
    (``pregame`` is point-in-time: last starter unless listed Out/Doubtful, no observed
    weather; ``sched`` uses the actual starter and observed weather and only reproduces the
    original research protocol)
  * nflverse ``games.csv`` (final scores and closing lines, joined for calibration and
    evaluation only)

Run (see docs/evaluation/joint_refit_2026-11-28/REPORT.md for the full pipeline):
  uv run python scripts/fit/fit_joint.py --mode pregame --bt .cache/bt \
      --games .cache/nflverse/games.csv --manifest .cache/nflverse/manifest.json \
      --out docs/evaluation/joint_refit_2026-11-28/pregame

All artifacts are written to a staging directory and published together only after the whole
fit succeeds, so an output directory never mixes files from different runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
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
    ap.add_argument("--mode", required=True, choices=["pregame", "sched", "blind"])
    ap.add_argument("--manifest", type=Path, help="nflverse manifest.json to publish alongside")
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

    if set(features["mode"]) != {args.mode}:
        raise SystemExit(f"backtest rows are not all mode {args.mode}: {set(features['mode'])}")

    games = pd.read_csv(args.games, low_memory=False)
    coverage = joint_refit.validate_coverage(features, games, seasons)
    frame = joint_refit.attach_outcomes(features, games)
    result = joint_refit.refit(frame, config)

    refit = joint_refit.coefficients(result)
    committed = joint_refit.committed_coefficients()
    payload = {
        "protocol": {
            "train_seasons": list(config.train_seasons),
            "fold_seasons": list(config.fold_seasons),
            "test_seasons": list(config.test_seasons),
            "enet": {"alpha": config.enet_alpha, "l1_ratio": config.enet_l1_ratio},
            "v4_ridge_alpha": config.v4_alpha,
            "stack_ridge_alpha": config.stack_alpha,
            "total_ridge_alpha": config.total_alpha,
            "calibration": (
                "slope-only Platt on out-of-sample served edges vs close, pushes excluded; "
                "cover uses a nested walk-forward stack (folds 2019-22), over uses 2018-22 OOF"
            ),
            "backtest_mode": args.mode,
        },
        "inputs": {
            "backtest_tables": {p.name: _sha256(p) for p in paths},
            "games_csv_sha256": _sha256(args.games),
            "qb_identity_versions": versions,
            "rows": len(features),
            "games_per_season": coverage,
            "enet_candidate_features": list(result.enet_features),
        },
        "metrics": result.metrics,
        "coefficient_diff": joint_refit.coefficient_diff(refit, committed),
    }
    artifacts = {
        "coefficients.json": {
            "model_id": f"stats_joint_v1_refit_2026_11_28_{args.mode}",
            "coefficients": refit,
        },
        "results.json": payload,
    }
    _publish(args.out, artifacts, args.manifest)
    print(json.dumps(result.metrics, indent=2))


def _publish(out: Path, artifacts: dict[str, object], manifest: Path | None) -> None:
    """Write every artifact into a staging dir next to ``out``, then swap the dir in."""
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        for name, body in artifacts.items():
            (stage / name).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
        if manifest is not None:
            shutil.copyfile(manifest, stage / "nflverse_manifest.json")
        old = None
        if out.exists():
            old = out.with_name(f".{out.name}.old.{os.getpid()}")
            os.replace(out, old)
        os.replace(stage, out)
        if old is not None:
            shutil.rmtree(old)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
