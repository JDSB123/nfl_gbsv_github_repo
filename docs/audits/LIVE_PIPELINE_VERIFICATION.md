# LIVE PIPELINE VERIFICATION

Updated: 2026-08-30 UTC

## Overview
Local pipelines:

1. `weekly-dry-run` — schedule, one odds snapshot, weather, features, walk-forward predictions.
2. `live-dry-run` — schedule, optional current quotes, always-15 cell board, operator HTML/CSV.

Neither path places bets. Quoted cells are `PASS`.

## Execution Proof
```bash
uv run gbsv-nfl pipeline weekly-dry-run --season 2026
uv run gbsv-nfl pipeline live-dry-run --season 2026
```
Status: mocked unit tests plus local execution on 2026-08-30. Live dry-run artifact: `data/pipeline/2026-08-30/` (gitignored) and `docs/audits/readiness/2026-08-30/dashboard.html`.

## Requirements Satisfied
* **15-cell market invariant**: every game emits 15 cells; tests in `tests/unit/test_live_cells.py` and `tests/leakage/test_point_in_time.py`.
* **Idempotent Odds**: snapshot capture is duplicate-aware (2026-08-30 rerun: 18 inserted / 126 dupes).
* **Weather**: resolved venues hit VirtualCrossing; unresolved skipped.
* **Features for SCHEDULED**: `build_dataset` outputs feature rows for games without scores. Consensus moneyline uses canonical team aliases, not raw provider names.
* **Model Quality & CLV**: FG baseline is `walk_forward_logistic_fg_baseline` when quote-complete n≥40; otherwise stub. CLV is null with an explicit reason.
* **Storage**: live outputs go to `data/pipeline/YYYY-MM-DD/` (gitignored). Audit copies live in `docs/audits/readiness/`.

## Azure Boundary
Function App `azfnw4mvyt43ca5us` authenticated `/api/health` and `/api/scope` were probed 2026-08-30 (200 / 15 cells). No TimerTriggers. No sibling MLB/dashboard resources were touched.
