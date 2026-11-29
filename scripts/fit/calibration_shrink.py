"""Pre-registered shrinkage of the FG cover/over and FG team-total calibration slopes.

Rule: docs/decisions/ADR_CALIBRATION_SHRINK.md (``gbsv_nfl.models.calibration_shrink``).
Estimates each slope and its SE on walk-forward out-of-fold rows of the training seasons only
(the in-repo joint refit, ``joint_refit.refit``), applies the positive-part shrink, then scores
the 2023-25 test seasons once for the pre-shrink (committed) vs shrunk slopes.

Inputs are read in place and never written:
  * the replay tables of ``scripts/research/score_gap/backtest_joint.py`` (``bt_<mode>_*.csv``)
  * nflverse ``games.csv`` (finals, closing lines and closing prices; used only for
    calibration and evaluation, never as model inputs)

Run (see docs/evaluation/calibration_shrink_2026-11-29/REPORT.md):
  uv run python scripts/fit/calibration_shrink.py --mode pregame --bt .cache/bt_pregame \
      --games .cache/nflverse/games.csv \
      --out docs/evaluation/calibration_shrink_2026-11-29/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models import calibration_shrink as cs
from gbsv_nfl.models import joint_refit
from gbsv_nfl.pipeline import board_preview_segments as seg

PRICE_COLUMNS = ("home_spread_odds", "away_spread_odds", "over_odds", "under_odds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(bt: Path, games_path: Path, mode: str) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    config = joint_refit.RefitConfig()
    seasons = sorted({*config.train_seasons, *config.test_seasons})
    paths = [bt / f"bt_{mode}_{season}.csv" for season in seasons]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"missing backtest tables: {missing}")
    features = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if sorted(features["model_id"].dropna().unique()) != ["stats_ensemble_v5_joint"]:
        raise SystemExit("backtest rows are not all on the joint path")
    if set(features["mode"]) != {mode}:
        raise SystemExit(f"backtest rows are not all mode {mode}")
    games = pd.read_csv(games_path, low_memory=False)
    joint_refit.validate_coverage(features, games, seasons)
    return joint_refit.attach_outcomes(features, games), games, paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bt", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--mode", default="pregame", choices=["pregame", "sched"])
    ap.add_argument("--out", type=Path, required=True, help="results.json to write")
    args = ap.parse_args()

    frame, games, paths = _load(args.bt, args.games, args.mode)
    config = joint_refit.RefitConfig()
    result = joint_refit.refit(frame, config)
    sigma_team = seg._sigmas("fg")["team"]

    # 1. Estimate on out-of-fold training rows only.
    samples = {
        "fg_cover": cs.oof_cover_sample(result),
        "fg_over": cs.oof_over_sample(result),
        "fg_team_total": cs.oof_team_total_sample(result, sigma_team),
    }
    if not set(samples["fg_cover"]["season"]) | set(samples["fg_over"]["season"]) <= set(
        config.train_seasons
    ):
        raise SystemExit("an estimation sample contains a non-training season")
    estimates = {name: cs.estimate(s, name) for name, s in samples.items()}
    # Same rows and slope as the refit's own Platt fit (no drift between the two code paths).
    for name, refit_a in (("fg_cover", result.cal_cover_a), ("fg_over", result.cal_over_a)):
        if abs(estimates[name].a_hat - refit_a) > 1e-9:
            raise SystemExit(f"{name}: slope {estimates[name].a_hat} != refit {refit_a}")

    beta = {
        side: seg.MC_TO_ANALYTIC_BETA[("fg", f"{side}_team_total")] for side in ("home", "away")
    }
    tt_shrunk = estimates["fg_team_total"].a_shrunk
    served = {
        "fg_cover_CAL_COVER_a": round(estimates["fg_cover"].a_shrunk, 5),
        "fg_over_CAL_OVER_a": round(estimates["fg_over"].a_shrunk, 5),
        # SEGMENT_CALIBRATION stores a slope on the Monte Carlo P: analytic a* / mean beta.
        "fg_team_total_SEGMENT_CALIBRATION_a": round(
            tt_shrunk / float(np.mean(list(beta.values()))), 4
        ),
    }

    # 2. Score 2023-25 once: pre-shrink (committed) vs shrunk slopes.
    test = result.test.merge(
        games.loc[:, ["game_id", *PRICE_COLUMNS]], on="game_id", how="left", validate="one_to_one"
    )
    pre = cs.PRE_SHRINK_SLOPES
    cover_slopes = {"committed": pre["fg_cover"], "shrunk": estimates["fg_cover"].a_shrunk}
    over_slopes = {"committed": pre["fg_over"], "shrunk": estimates["fg_over"].a_shrunk}
    projections = {
        "committed_projection": (
            test["qbadj_margin"].to_numpy(dtype=float),
            test["qbadj_total"].to_numpy(dtype=float),
        ),
        "refit_projection": (
            joint_refit._served_margin(test, test["refit_stacked"].to_numpy()),
            joint_refit._served_total(test, test["refit_total"].to_numpy()),
        ),
    }
    scores: dict[str, Any] = {}
    for label, (margin, total) in projections.items():
        scores[label] = {
            "fg_cover": cs.score_side_market(
                test,
                margin,
                line="spread_line",
                actual="result",
                price_a="home_spread_odds",
                price_b="away_spread_odds",
                sd=config.cover_sd,
                slopes=cover_slopes,
            ),
            "fg_over": cs.score_side_market(
                test,
                total,
                line="total_line",
                actual="total",
                price_a="over_odds",
                price_b="under_odds",
                sd=config.over_sd,
                slopes=over_slopes,
            ),
        }
    margin, total = projections["committed_projection"]
    tt_slopes = {
        "committed": {k: pre["fg_team_total_mc"] * b for k, b in beta.items()},
        "shrunk": {k: tt_shrunk for k in beta},
    }
    tt_test = cs.team_total_sample(test, margin, total, sigma_team)
    scores["committed_projection"]["fg_team_total"] = cs.score_team_totals(tt_test, tt_slopes)
    # The committed team-total slope was fit on 2023-24, so only 2025 is out of sample for it.
    scores["committed_projection"]["fg_team_total_2025_only"] = cs.score_team_totals(
        tt_test[tt_test["season"] == 2025], tt_slopes
    )

    payload = {
        "rule": {
            "id": cs.RULE_ID,
            "adr": "docs/decisions/ADR_CALIBRATION_SHRINK.md",
            "formula": "a* = max(0, a_hat) * max(0, 1 - (z * se / a_hat)^2), z = 1.959964",
            "se": "max(observed-information SE, sandwich SE clustered by (season, week))",
            "estimation_rows": (
                "walk-forward out-of-fold training rows only: cover nested 2019-22, over "
                "2018-22, team totals 2019-22 (two per game, derived line)"
            ),
            "test_seasons": list(config.test_seasons),
        },
        "inputs": {
            "mode": args.mode,
            "backtest_tables": {p.name: _sha256(p) for p in paths},
            "games_csv_sha256": _sha256(args.games),
            "sigma_team": round(sigma_team, 4),
            "mc_to_analytic_beta_fg_team_total": beta,
        },
        "estimates": {name: e.as_dict() for name, e in estimates.items()},
        "pre_shrink_slopes": pre,
        "served_after_rule": served,
        "test_2023_25": scores,
    }
    _write(args.out, payload)
    print(json.dumps({"estimates": payload["estimates"], "served": served}, indent=2))


def _write(out: Path, payload: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", dir=out.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
