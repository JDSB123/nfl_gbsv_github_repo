"""Refit ``segment_score_coefs`` (1H/1Q ridge team-points model) from nflverse play-by-play.

Inputs:
  * ``pbp_<season>.csv.gz`` for every feature season (``--pbp-dir``, default 2015-2025), plus
    optional later seasons (``--extra-pbp SEASON=PATH``) scored as an out-of-sample holdout for
    both the committed and the refit coefficients
  * nflverse ``games.csv`` (completed games, dates and final scores for validation)

Run (see docs/evaluation/segment_qb_refit_2026-11-29/REPORT.md):
  uv run python scripts/fit/fit_segment_scores.py --pbp-dir .cache/nflverse \
      --games .cache/nflverse/games.csv \
      --out docs/evaluation/segment_qb_refit_2026-11-29/segment_scores

Artifacts are staged and swapped in together (atomic publish). Production is not changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gbsv_nfl.models import refit_common, segment_score_refit


def _extra(values: list[str]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for item in values:
        season, _, path = item.partition("=")
        out[int(season)] = Path(path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pbp-dir", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra-pbp", action="append", default=[], metavar="SEASON=PATH")
    ap.add_argument("--manifest", type=Path, help="nflverse manifest.json to publish alongside")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    extra = _extra(args.extra_pbp)
    config = segment_score_refit.SegmentScoreConfig(extra_holdout_seasons=tuple(sorted(extra)))
    seasons = sorted(
        {*config.production_train_seasons, *config.holdout_train_seasons, *config.test_seasons}
    )
    paths = {s: args.pbp_dir / f"pbp_{s}.csv.gz" for s in seasons} | extra
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing pbp files: {missing}")
    by_season = refit_common.load_segment_rows(paths, workers=args.workers)
    rows = [r for s in sorted(by_season) for r in by_season[s]]
    games = pd.read_csv(args.games, low_memory=False)
    outcomes = refit_common.segment_outcomes(
        rows, games, sorted(paths), allow_extra_pbp=tuple(extra)
    )
    result = segment_score_refit.refit(rows, outcomes, config)

    prod = segment_score_refit.coefficients(
        result.production_fits, result.halflife, result.raw_means, config.production_train_seasons
    )
    hold = segment_score_refit.coefficients(
        result.holdout_fits,
        result.halflife,
        result.holdout_raw_means,
        config.holdout_train_seasons,
    )
    payload = {
        "protocol": {
            "feature_first_season": config.feature_first_season,
            "walk_forward_folds": list(config.fold_seasons),
            "holdout_train_seasons": list(config.holdout_train_seasons),
            "test_seasons": list(config.test_seasons),
            "production_train_seasons": list(config.production_train_seasons),
            "extra_holdout_seasons": list(config.extra_holdout_seasons),
            "grid": {"alpha": list(config.alphas), "halflife_games": list(config.halflives)},
            "selection": (
                f"pooled out-of-fold team-points {config.selection_metric}; "
                "shared half-life, alpha per segment"
            ),
            "standardization": "training mean, sample sd (ddof=1); prediction floored at 0",
            "features": "EWMA over each team's games dated strictly before the game (pregame)",
        },
        "inputs": {
            "pbp_sha256": {
                f"pbp_{s}.csv.gz": refit_common.sha256_file(p) for s, p in sorted(paths.items())
            },
            "games_csv_sha256": refit_common.sha256_file(args.games),
            "games_per_season": refit_common.season_counts(outcomes),
            "extra_pbp_games_not_yet_in_schedule": int(outcomes.attrs["dropped_extra_pbp"]),
        },
        "walk_forward_error": result.cv,
        "metrics": result.metrics,
    }
    artifacts = {
        "coefficients.json": {
            "model_id": "stats_segment_ridge_v1_refit_2026_11_29",
            "production_protocol_fit": prod,
            "holdout_fit": hold,
        },
        "results.json": payload,
    }
    copies = {"nflverse_manifest.json": args.manifest} if args.manifest else {}
    refit_common.publish_dir(args.out, artifacts, copies)
    print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()
