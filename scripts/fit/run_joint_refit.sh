#!/usr/bin/env bash
# End-to-end, reproducible refit of the stats_joint_v1 coefficients.
#   1. download the nflverse inputs (mutable upstream; manifest.json records URL, size, sha256)
#   2. replay production predict() week by week for 2016-2025 (data strictly before each week)
#   3. refit v4 / elastic net / stack / v3 total / Platt slopes and score 2023-25 once
# Usage: bash scripts/fit/run_joint_refit.sh [OUT_DIR]   (default docs/evaluation/joint_refit_2026-11-28)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-docs/evaluation/joint_refit_2026-11-28}"
CACHE="${NFLVERSE_CACHE:-$PWD/.cache/nflverse}"
BT="${BT_DIR:-$PWD/.cache/bt}"
JOBS="${JOBS:-4}"

uv run python scripts/fit/fetch_nflverse_cache.py --out "$CACHE" --first 2014 --last 2025
mkdir -p "$BT"
export NFLVERSE_CACHE="$CACHE" NFLVERSE_EXTRA="$CACHE" BT
seq 2016 2025 | xargs -P "$JOBS" -I{} sh -c \
  'uv run python scripts/research/score_gap/backtest_joint.py {} --mode sched --out "$BT" > "$BT/log_{}.txt" 2>&1 || { echo "season {} failed, see $BT/log_{}.txt"; exit 255; }'
uv run python scripts/fit/fit_joint.py --bt "$BT" --games "$CACHE/games.csv" --out "$OUT"
cp "$CACHE/manifest.json" "$OUT/nflverse_manifest.json"
