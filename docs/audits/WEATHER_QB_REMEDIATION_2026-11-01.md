# 2026-11-01 — Weather forecast priority and QB blocker observability

## Evidence and root cause

- `model_pipeline._run_refresh_slot` caps forecast-provider calls at
  `weather_venue_limit_per_run` (default 10), but the prior
  `weather_fetch_candidates` ordered only by next kickoff. Every two-hour
  refresh could re-fetch the same covered games while leaving later games without
  a current forecast.
- Newly ingested forecasts were previously written to the daily forecast snapshot
  by the hosted wrapper **after** `run_model_pipeline` had already rebuilt its
  board. Fresh data could therefore miss the board produced in that same run.
- The 2026-11-01 19:20 UTC production `FEATURE_HEALTH_ALERT` reported
  `weather_missing_outdoor_rate=0.5833` and
  `qb_blocked_rate=0.0312` for 32 board games. Aggregate logging did not identify
  the affected canonical game IDs.

## Changes

- Sort weather candidates with **uncaptured or stale forecasts first** and
  retain kickoff order within that priority. Read timestamped forecasts from
  the existing blob-backed snapshot. Treat forecasts older than six hours or
  lacking temperature/wind as refresh candidates; never synthesize values.
- Skip paid calls for fully present, recent weather forecasts.
- Write a local forecast snapshot before the same run builds its board.
  Hosted runs stamp the board at the actual observation-availability time,
  whereas offline replay retains its caller-supplied historical as-of; this
  prevents post-as-of weather leakage. The normal persistence process uploads
  the artifacts after computation.
- Log affected canonical IDs and bounded QB blocker reasons with existing
  rate alerts. Missing weather or contradictory QB evidence remains visible.
- Do not modify the 15-cell market contract, model coefficients, historical data,
  official selections, or `PASS` staking policy.

## Regression / required CI

```sh
PYTHONPATH=src uv run pytest tests/unit/test_weather_fetch_horizon.py tests/unit/test_feature_health.py -q
uv run ruff check .
uv run mypy --strict src
```

Confirm production with:
- `WEATHER_FETCH_PRIORITY` counts during a real hourly refresh;
- a new board's weather sources and `FEATURE_HEALTH_ALERT` offender IDs;
- final production `source_revision`, quote freshness and `staking_policy=PASS`.

No change to market-skill validation or total recalibration is authorized by this patch.
