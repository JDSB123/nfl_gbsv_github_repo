#!/usr/bin/env bash
set -euo pipefail
# Local/ADO scheduled board. Capture stays opt-in to protect quota.
SEASON="${1:-2026}"
CAPTURE_LIMIT="${2:-0}"
uv run gbsv-nfl pipeline board --season "${SEASON}" --capture-limit "${CAPTURE_LIMIT}"
uv run gbsv-nfl reports coverage --date $(date -u +%Y-%m-%d)
