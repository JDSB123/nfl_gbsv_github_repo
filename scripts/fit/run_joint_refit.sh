#!/usr/bin/env bash
# End-to-end, reproducible refit of the stats_joint_v1 coefficients.
#   1. download the nflverse inputs (mutable upstream; manifest.json records URL, size, sha256)
#   2. replay production predict() week by week for 2016-2025 (data strictly before each week)
#   3. refit v4 / elastic net / stack / v3 total / Platt slopes and score 2023-25 once
#
# Two replay modes, each in its own directories:
#   pregame - point-in-time (primary): target-week QB = last starter unless listed Out/Doubtful
#             on that week's pre-game injury report; no observed game-day weather.
#   sched   - the original research protocol (actual starter, observed weather). Only a
#             reproduction check of the committed coefficients; it uses hindsight inputs.
#
# Usage: bash scripts/fit/run_joint_refit.sh [OUT_DIR] [MODES]
#   OUT_DIR defaults to docs/evaluation/joint_refit_2026-11-28; MODES to "pregame sched".
# Temp files are unique per process and renamed into place, so runs sharing a cache are safe;
# use separate BT_ROOT directories to keep concurrent replays fully isolated.
# The segment (segment_score_coefs, SEGMENT_PARAMS, SEGMENT_CALIBRATION) and stats_qb_adjust
# fitters read these replay tables; run scripts/fit/run_segment_qb_refit.sh afterwards.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-docs/evaluation/joint_refit_2026-11-28}"
MODES="${2:-pregame sched}"
CACHE="${NFLVERSE_CACHE:-$PWD/.cache/nflverse}"
BT_ROOT="${BT_ROOT:-$PWD/.cache}"
JOBS="${JOBS:-4}"

uv run python scripts/fit/fetch_nflverse_cache.py --out "$CACHE" --first 2014 --last 2025
export NFLVERSE_CACHE="$CACHE" NFLVERSE_EXTRA="$CACHE"
for mode in $MODES; do
  BT="$BT_ROOT/bt_$mode"
  mkdir -p "$BT"
  export BT mode
  seq 2016 2025 | xargs -P "$JOBS" -I{} sh -c \
    'uv run python scripts/research/score_gap/backtest_joint.py {} --mode "$mode" --out "$BT" > "$BT/log_{}.txt" 2>&1 || { echo "season {} ($mode) failed, see $BT/log_{}.txt"; exit 255; }'
  uv run python scripts/fit/fit_joint.py --mode "$mode" --bt "$BT" \
    --games "$CACHE/games.csv" --manifest "$CACHE/manifest.json" --out "$OUT/$mode"
done
