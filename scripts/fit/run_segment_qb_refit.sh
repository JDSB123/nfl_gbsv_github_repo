#!/usr/bin/env bash
# Reproducible refit of the segment and QB-adjust coefficient sets (candidates only; production
# constants are not touched):
#   segment_scores       segment_score_coefs (1H/1Q ridge team points), from nflverse pbp
#   segment_params       board_preview_segments.SEGMENT_PARAMS (shares, residual SDs, rho)
#   segment_calibration  the fittable part of SEGMENT_CALIBRATION (FG moneyline, team totals)
#   qb_adjust/<mode>     stats_qb_adjust MARGIN_STACK / TOTAL_STACK
#
# Needs the FG replay tables bt_<mode>_<season>.csv (2016-2025, modes pregame and sched) that
# scripts/fit/run_joint_refit.sh builds under $BT_ROOT/bt_<mode>; run that first.
#
# Usage: bash scripts/fit/run_segment_qb_refit.sh [OUT_DIR]
#   OUT_DIR             default docs/evaluation/segment_qb_refit_2026-11-29
#   NFLVERSE_CACHE      nflverse cache (default .cache/nflverse)
#   BT_ROOT             parent of bt_pregame/ and bt_sched/ (default .cache)
#   EXTRA_HOLDOUT       later season scored out of sample by segment_scores (default 2026; empty
#                       to skip). Its pbp goes to EXTRA_PBP_CACHE (default .cache/nflverse_extra).
#   SKIP_FETCH=1        read the caches as they are (no download, no manifest rewrite)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-docs/evaluation/segment_qb_refit_2026-11-29}"
CACHE="${NFLVERSE_CACHE:-$PWD/.cache/nflverse}"
BT_ROOT="${BT_ROOT:-$PWD/.cache}"
EXTRA_HOLDOUT="${EXTRA_HOLDOUT-2026}"
EXTRA_CACHE="${EXTRA_PBP_CACHE:-$PWD/.cache/nflverse_extra}"
JOBS="${JOBS:-4}"

if [ "${SKIP_FETCH:-0}" != "1" ]; then
  uv run python scripts/fit/fetch_nflverse_cache.py --out "$CACHE" --first 2014 --last 2025
fi
for mode in pregame sched; do
  for season in $(seq 2016 2025); do
    if [ ! -f "$BT_ROOT/bt_$mode/bt_${mode}_$season.csv" ]; then
      echo "missing $BT_ROOT/bt_$mode/bt_${mode}_$season.csv: run scripts/fit/run_joint_refit.sh" >&2
      exit 1
    fi
  done
done

extra=()
if [ -n "$EXTRA_HOLDOUT" ]; then
  if [ "${SKIP_FETCH:-0}" != "1" ]; then
    uv run python scripts/fit/fetch_nflverse_cache.py --out "$EXTRA_CACHE" \
      --first "$EXTRA_HOLDOUT" --last "$EXTRA_HOLDOUT" --pbp-only
  fi
  extra=(--extra-pbp "$EXTRA_HOLDOUT=$EXTRA_CACHE/pbp_$EXTRA_HOLDOUT.csv.gz")
fi

uv run python scripts/fit/fit_segment_scores.py --pbp-dir "$CACHE" --games "$CACHE/games.csv" \
  --manifest "$CACHE/manifest.json" --workers "$JOBS" "${extra[@]}" --out "$OUT/segment_scores"
uv run python scripts/fit/fit_segment_params.py --mode pregame --bt "$BT_ROOT/bt_pregame" \
  --pbp-dir "$CACHE" --games "$CACHE/games.csv" --manifest "$CACHE/manifest.json" \
  --workers "$JOBS" --params-out "$OUT/segment_params" \
  --calibration-out "$OUT/segment_calibration"
for mode in pregame sched; do
  uv run python scripts/fit/fit_qb_adjust.py --mode "$mode" --bt "$BT_ROOT/bt_$mode" \
    --games "$CACHE/games.csv" --manifest "$CACHE/manifest.json" --out "$OUT/qb_adjust/$mode"
done
