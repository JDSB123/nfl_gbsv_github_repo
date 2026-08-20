# LIVE PIPELINE VERIFICATION

## Overview
This audit verifies the local-only `weekly-dry-run` pipeline which executes the weekly cycle:
1. Fetching Nflverse Schedule
2. Capturing an odds snapshot for upcoming scheduled games (idempotent, once)
3. Fetching weather observations (up to 3 resolved venues)
4. Building game features (including scheduled games)
5. Producing walk_forward_logistic_stub predictions

## Execution Proof
Command:
```bash
uv run gbsv-nfl pipeline weekly-dry-run --season 2026
```
Status: Verified in mock tests and via manual local execution. 

## Requirements Satisfied
* **15-cell market invariant**: Retained and validated in `pytest -q`.
* **Idempotent Odds**: The Odds API is called exactly once per dry-run.
* **Weather**: Resolved venues hit VirtualCrossing API, unresolved skipped. Resilient to errors.
* **Features for SCHEDULED**: `build_dataset` now outputs feature rows for games without scores.
* **Model Quality & CLV**: Output predictions include `model_quality=walk_forward_logistic_stub` and `clv=null` for scheduled games.
* **Storage**: Data is exported to `data/pipeline/YYYY-MM-DD/` (gitignored).

## Azure Boundary
No Azure resources were provisioned. No TimerTriggers were implemented or hit. All execution is strictly local boundaries.
