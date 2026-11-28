# PICKS_ENDPOINT_REPAIR_2026-09-11

> **Superseded in part (2026-09-21).** The lookahead-widening fallback and the payload fields
> `effective_lookahead_hours` / `lookahead_fallback_applied` described below were removed by
> [NO_SILENT_FAILURES_2026-09-21.md](NO_SILENT_FAILURES_2026-09-21.md). The pick card now reports
> `candidate_window`, `quote_window`, and `blocked_reasons` instead, and never widens the window.
> The readiness blocker text changed from `insufficient games covered today` to
> `insufficient games covered in serving window`.

## Summary

Hosted picks were returning fail-closed responses despite valid model artifacts. The endpoint now returns non-empty research picks when readiness and market conditions are satisfied.

## Root Cause

- Hosted route `picks/today` used default readiness thresholds from `ReadinessThresholds`.
- Default `min_games_covered_today` was `4`.
- During an early-slate window, coverage was `1`, producing:
  - `503 Service Unavailable`
  - blocker `insufficient games covered today: 1 < 4`

## Fixes Applied

- Added configurable hosted picks readiness settings:
  - `hosted_picks_min_games_covered` (default `1`)
  - `hosted_picks_min_full_15_groups` (default `1`)
  - `hosted_picks_max_observation_age_hours` (default `8`)
- Updated `picks/today` to call `evaluate_readiness` with explicit thresholds from settings.
- Kept explicit fail-closed fields in error payloads:
  - `pick_count`
  - `picks`
- Retained pick-card output improvements:
  - `effective_lookahead_hours`
  - `lookahead_fallback_applied`
  - `pick_count`
  - `picks`

## Validation

Commands executed:

1. `uv run python -m pytest` (via task `quality: tests`)
2. `uv run ruff check .` (via task `quality: ruff`)
3. `uv run mypy` (via task `quality: mypy`)
4. `bash ./scripts/ado/deploy_nonprod.sh` with:
   - `AZD_ENV_NAME=nfl-gbsv-v126-dev`
   - `AZURE_LOCATION=centralus`
   - `AZURE_RESOURCE_GROUP=nfl_gbsv_v1.26_az_rg`
5. `bash ./scripts/ado/verify_postdeploy.sh` with:
   - `AZURE_RESOURCE_GROUP=nfl_gbsv_v1.26_az_rg`

Hosted smoke result at `2026-09-11T02:23:12Z`:

```text
predictions_status=AVAILABLE
predictions_staking_policy=PASS
predictions_production_fetch=/fetch/nfl
picks_ready=True
picks_staking_policy=PASS
picks_lookahead_hours=24
picks_effective_lookahead_hours=24
picks_fallback=False
picks_tracking_lean_count=5
picks_pick_count=5
```

## Scope and Safety

- Scope remains NFL only.
- Official staking policy remains `PASS`.
- No secrets were committed or printed.