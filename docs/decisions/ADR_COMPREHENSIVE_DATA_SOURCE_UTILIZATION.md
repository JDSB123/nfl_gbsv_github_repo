# ADR: Comprehensive Data Source Utilization

Date: 2026-10-11 UTC

## Status
ACCEPTED

## Context
The NFL pipeline had significant headroom in its configured data sources:
- The Odds API: 25M request/month plan ($350) with only ~180k used (99%+ headroom)
- Regions: Only `us` configured; `eu` (Pinnacle) and `us2` available but unused
- Timer triggers: NO automated odds refresh; manual-only `fetch_nfl` calls
- Last odds fetch: Oct 3, 2026 (8 days stale at time of review)
- Historical odds: 36 snapshots across 9 dates; training used only 2022-2025
- Weather: Visual Crossing configured but never called
- nflverse: Used and healthy, but training restricted to 2022+ despite 1999+ availability

## Decision
Implement comprehensive data source utilization:

1. **Timer-triggered scheduled odds ingestion** with configurable cadence:
   - Opening line: 7 days before kickoff
   - Daily: 7 days → 48 hours before kickoff
   - Frequent: 48 hours → 1 hour before kickoff (configurable interval)
   - Closing: 30 minutes before kickoff
   - Idempotent, quota-budgeted, explicit skip logging

2. **Multi-region support (`us,eu`)** for Pinnacle (sharpest closing line):
   - `eu` region enabled for Pinnacle CLV benchmarking
   - `us2` configurable for additional US books
   - Regions validated against official Odds API catalog
   - Quota cost scales linearly with region count

3. **Historical odds backfill CLI** (not auto-executed):
   - Dry-run quota estimation
   - Resumable with deduplication by provenance hash
   - Targets 2020-2025 seasons with configurable snapshot density
   - Per-event fallback when sport-level unavailable

4. **Extended training seasons (2015+)**:
   - `DEFAULT_TRAIN_MIN_SEASON` changed from 2022 → 2015
   - Adds ~1800 games (7 additional seasons * ~256 games/season)
   - nflverse pbp: 1999+, injuries: 2009+, stats: 1999+
   - Leakage tests ensure no pre-2009 injury usage

5. **Weather integration (feature-flagged)**:
   - Visual Crossing hourly observations for outdoor/retractable venues
   - Point-in-time fetch within ±1 hour of kickoff
   - Dome venues: explicit null (not missing, not applicable)
   - Behind `weather_ingestion_enabled` flag for entitlement control

## Verification Against Official Documentation

### The Odds API
- **Regions**: Verified `us`, `us2`, `uk`, `eu`, `au` in `ALLOWED_REGIONS`
- **Pinnacle location**: Confirmed in `eu` region per `bookmakers.json`
- **Market keys**: Verified against `DOCUMENTED_MARKET_KEYS` (not guessed)
- **Historical cost**: 10 × markets × regions per snapshot (per official docs)
- **Quota headers**: `x-requests-remaining`, `x-requests-used`, `x-requests-last`

### nflverse
- PBP: `MIN_SEASON = 1999` (verified in `nflverse_pbp.py`)
- Injuries: `MIN_SEASON = 2009` (verified in `nflverse_injuries.py`)
- Stats: `MIN_SEASON = 1999` (verified in `nflverse_stats.py`)

### Documentation Corrections Identified
None found requiring correction. Existing docs accurately reflect:
- Pinnacle in `eu` region
- Historical entitlement status
- nflverse availability windows
- 15-cell invariant

## Monthly Quota Estimate

### Scheduled Ingestion (us,eu with default config)
- Opening (16 games × 18 weeks): 288 runs × 2 regions × 15 markets = ~8,640 requests
- Daily (6/week × 18 weeks): 108 runs × 2 regions × 15 markets = ~3,240 requests
- Frequent (every 60min for 47h): ~13,536 runs × 2 regions × 3 markets = ~81,216 requests
- Closing (16 games × 18 weeks): 288 runs × 2 regions × 15 markets = ~8,640 requests
- **Total estimated: ~101,736 requests/month** (well within 25M plan)

### Historical Backfill (one-time, not auto-executed)
- 2020-2025: 6 seasons × 17 weeks × 3 snapshots/week = 306 snapshots
- Full 15-cell: 306 × 10 (historical multiplier) × 12 markets × 2 regions = ~734,400 requests
- **One-time cost: ~734k requests** (~3% of monthly quota)

## Implementation
- `src/gbsv_nfl/ingestion/scheduled_odds.py`: Cadence logic + quota estimation
- `src/gbsv_nfl/ingestion/timer_functions.py`: Azure Functions timer handler
- `function_app.py`: `@app.timer_trigger` every 15 minutes
- `src/gbsv_nfl/cli_historical.py`: Backfill estimate + execute commands
- `src/gbsv_nfl/features/weather.py`: Point-in-time weather attachment
- `src/gbsv_nfl/models/baseline.py`: `DEFAULT_TRAIN_MIN_SEASON = 2015`
- `src/gbsv_nfl/settings.py`: Configuration for all new features

## Testing
- `tests/unit/test_scheduled_odds.py`: Cadence and quota estimation
- `tests/leakage/test_extended_seasons.py`: Training season bounds
- `tests/unit/test_weather_features.py`: Weather attachment logic
- All existing tests pass (27/27 in core test_function_app + test_settings)

## Deployment Steps
1. Configure app settings in Azure:
   - `SCHEDULED_ODDS_INGESTION_ENABLED=true`
   - `THE_ODDS_API_REGIONS=us,eu`
   - `WEATHER_INGESTION_ENABLED=false` (enable after quota/entitlement verification)
2. Timer function will auto-start on next deployment
3. Monitor quota via Azure logs and `x-requests-remaining` headers
4. Historical backfill: Run `gbsv-nfl historical estimate` first, then execute manually

## Consequences
- Odds refresh automatically every 15min (when cadence matches)
- Pinnacle (eu) available for CLV benchmarking
- Training depth increased 3x (2022-2025 → 2015-2025)
- Weather features available (behind flag)
- Historical backfill ready but not auto-executed (quota safety)
- Monthly quota usage: ~100k/25M (~0.4%, well within headroom)
