# Data Source PACE Plan — NFL GBSV System

## Overview

PACE = Primary, Alternate, Contingency, Emergency

This document defines the prioritized failover chain for each critical data domain, ensuring no single provider is a point of failure. Every source carries explicit health status and provenance tags that surface in predictions, the board, and telemetry.

## Guiding Principles

1. **Automatic Failover**: When P fails health check, fall through to A → C → E without manual intervention
2. **Provenance Tagging**: Every observation records its source tier (P/A/C/E) and degradation flags
3. **Health Checks**: Periodic verification of endpoint availability, schema compliance, and freshness
4. **Degraded Status**: Surfaced prominently on prediction board and in telemetry
5. **No Silent Substitution**: Missing data from a tier never fabricates a replacement; it falls through or blocks
6. **Verified Endpoints**: Each public endpoint tested with real calls before wiring
7. **Test Coverage**: Every failover path has integration tests

## PACE Matrix by Domain

### 1. Live Odds (Pre-Kickoff Market Quotes)

| Tier | Source | Coverage | Freshness | Cost | Health Check |
|------|--------|----------|-----------|------|--------------|
| **Primary** | The Odds API (us,eu regions) | 11 US books, Pinnacle | ~30s-2min | $$$ (metered) | GET /v4/sports/americanfootball_nfl |
| **Alternate** | The Odds API (second key via config) | Same | ~30s-2min | $$$ (separate account) | GET /v4/sports/americanfootball_nfl |
| **Contingency** | BetsAPI (stub behind feature flag) | TBD | TBD | $ (subscription lapsed) | GET /v3/events/upcoming |
| **Emergency** | Refuse stale (existing 8h gate) | - | - | - | Check last successful capture timestamp |

**Degradation Flags**:
- `odds_source_tier: "alternate"` when not using primary
- `odds_freshness_warning: true` when > 4h old
- `odds_book_count: N` when < 6 books available
- `stale_odds_block: true` when > 8h (no predictions emitted)

**Pinnacle CLV Failover**:
Pinnacle must NOT be a single point of failure for CLV benchmarking.

CLV Benchmark Hierarchy:
1. **Primary**: Pinnacle closing line (pre-kickoff, two-sided no-vig)
2. **Alternate**: No-vig multi-book consensus close (≥6 books, median)
3. **Contingency**: nflverse schedule closing lines (historical only, no live)
4. **Emergency**: Verified historical closes from prior captures (same season only)

When Pinnacle is unavailable, CLV calculations use the highest available tier and tag the result with `clv_benchmark_source: "consensus_close"` etc.

### 2. Schedule, Results, and Play-by-Play

| Tier | Source | Coverage | Freshness | Cost | Health Check |
|------|--------|----------|-----------|------|--------------|
| **Primary** | nflverse (nflverse/nfldata GitHub) | 1999-present, complete | ~15min post-game | Free (public) | GET latest schedule commit SHA |
| **Alternate** | ESPN public scoreboard API | 2002-present, complete | ~1min post-play | Free (undocumented) | GET /apis/site/v2/sports/football/nfl/scoreboard |
| **Contingency** | Hold grading until P/A available | - | - | - | Manual intervention only |
| **Emergency** | (none) | - | - | - | - |

**Degradation Flags**:
- `schedule_source: "espn"` when not using nflverse
- `pbp_unavailable: true` when EPA/efficiency features cannot be computed
- `grading_held: true` when results not yet confirmed (blocks staking/CLV)

### 3. Injuries and Player Status

| Tier | Source | Coverage | Freshness | Cost | Health Check |
|------|--------|----------|-----------|------|--------------|
| **Primary** | nflverse injuries (nflverse/nfldata GitHub) | Week-by-week, historical | ~1 day lag | Free (public) | GET latest injuries commit SHA |
| **Alternate** | ESPN injuries API | Current week only | ~1 hour lag | Free (undocumented) | GET /apis/site/v2/sports/football/nfl/teams/{team}/injuries |
| **Contingency** | Last-known status flagged stale | Historical only | Stale | - | Age check on last update |
| **Emergency** | Block affected games | - | - | - | Omit injury features, mark games as degraded |

**Degradation Flags**:
- `injury_source: "espn"` when not using nflverse
- `injury_data_stale: true` when > 7 days old
- `injury_data_missing: true` when no source available
- `affected_games_blocked: true` when key games cannot be priced safely

### 4. Weather (Pre-Game Forecast)

| Tier | Source | Coverage | Freshness | Cost | Health Check |
|------|--------|----------|-----------|------|--------------|
| **Primary** | Visual Crossing Timeline API | Global (including London) | Hourly forecast | $$$ (metered) | GET /timeline/{lat},{lon}/{start}/{end} |
| **Alternate** | NOAA NWS API (US only) | US venues only | Hourly forecast | Free (public) | GET /points/{lat},{lon}/forecast/hourly |
| **Contingency** | Open-Meteo (free, international) | Global | Hourly forecast | Free (public, 10k/day) | GET /v1/forecast?latitude={lat}&longitude={lon} |
| **Emergency** | Neutral weather (all outdoor=typical) with confidence penalty | - | - | - | Use historical venue averages, reduce confidence |

**Degradation Flags**:
- `weather_source: "noaa"` / `"open_meteo"` / `"neutral"` when not Visual Crossing
- `weather_confidence_penalty: 0.1` when using neutral (reduce edge by 10%)
- `international_venue_degraded: true` when NOAA used for non-US game

### 5. Historical Odds (Backfill, Training Data)

No real-time failover; backfill is a one-time operation.

Sources (already implemented):
- nflverse schedule closing lines (2006-2025)
- Stored Odds API captures (2022+)
- Manual verified historical spreadsheets (Australia Sports Betting)

## Implementation Architecture

### Core Components

1. **Health Check Service** (`src/gbsv_nfl/pace/health.py`)
   - Periodic endpoint verification (every 5 minutes)
   - Schema validation on sample responses
   - Latency measurement
   - Success rate tracking (rolling 24h window)

2. **Provider Registry** (`src/gbsv_nfl/pace/registry.py`)
   - Centralized PACE configuration per domain
   - Automatic tier selection based on health
   - Provider metadata (cost, coverage, SLA)

3. **Failover Manager** (planned; not implemented — the unused prototype was removed in the 2026-10-15 cleanup)
   - Walk PACE chain on provider errors
   - Retry logic with exponential backoff
   - Circuit breaker per provider
   - Telemetry emission on tier changes

4. **Provenance Tagger** (`src/gbsv_nfl/pace/provenance.py`)
   - Attach source tier to every observation
   - Track degradation flags per prediction
   - Aggregate board-level status

### Data Flow

```
Request → Failover Manager
           ↓
       Health Check (is Primary healthy?)
           ↓ YES: Use Primary
           ↓ NO: Try Alternate
                   ↓ YES: Use Alternate (tag degraded)
                   ↓ NO: Try Contingency
                           ↓ YES: Use Contingency (tag degraded)
                           ↓ NO: Emergency fallback or block
```

Every result carries:
```python
{
    "data": {...},
    "provenance": {
        "domain": "odds",
        "source_tier": "alternate",  # P/A/C/E
        "provider": "the_odds_api_key2",
        "retrieved_at_utc": "2026-10-11T16:00:00Z",
        "health_status": "degraded",
        "degradation_flags": ["odds_source_tier_alternate", "book_count_low"]
    }
}
```

### Board Integration

Prediction board includes top-level status:
```json
{
    "ready": false,
    "serving_status": "DEGRADED_ALTERNATE_SOURCES",
    "degradation_summary": {
        "odds_tier": "alternate",
        "weather_tier": "contingency",
        "injury_data_stale": true
    },
    "degradation_flags": [
        "odds_using_alternate_key",
        "weather_using_open_meteo",
        "injury_data_7d_stale"
    ],
    "predictions": [...]
}
```

### Telemetry

Every provider call emits structured logs and metrics:
```python
logger.info(
    "provider_request",
    extra={
        "domain": "odds",
        "tier": "primary",
        "provider": "the_odds_api",
        "result": "success",
        "latency_ms": 450,
        "fallback_triggered": False
    }
)
```

Application Insights custom metrics:
- `provider_health_score{domain, tier, provider}`: 0.0-1.0
- `provider_latency_ms{domain, tier, provider}`: P50/P95/P99
- `failover_events{domain, from_tier, to_tier}`: Count
- `degraded_predictions_pct`: Percentage using non-primary sources

## Endpoint Verification

Before wiring any provider, verify with real calls:

### The Odds API (Primary/Alternate)
```bash
curl -H "x-api-key: $THE_ODDS_API_KEY" \
  'https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds?regions=us,eu&markets=h2h,spreads,totals'
```
Expected: HTTP 200, JSON with `bookmakers[]` array

### ESPN Scoreboard (Alternate for Schedule/Results)
```bash
curl 'https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard'
```
Expected: HTTP 200, JSON with `events[]` array

### ESPN Injuries (Alternate for Injuries)
```bash
curl 'https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/1/injuries'
# Team IDs: 1-32, need mapping to canonical teams
```
Expected: HTTP 200, JSON with `injuries[]` or `athletes[]`

### NOAA NWS (Alternate for Weather, US only)
```bash
# Step 1: Get grid coordinates
curl 'https://api.weather.gov/points/39.7589,-84.1916'  # e.g., Cincinnati
# Step 2: Use forecast URL from response
curl 'https://api.weather.gov/gridpoints/ILN/60,80/forecast/hourly'
```
Expected: HTTP 200, JSON with `properties.periods[]`

### Open-Meteo (Contingency for Weather)
```bash
curl 'https://api.open-meteo.com/v1/forecast?latitude=51.5559&longitude=-0.2796&hourly=temperature_2m,windspeed_10m,precipitation'
```
Expected: HTTP 200, JSON with `hourly` object

## Test Coverage

### Unit Tests
- `tests/unit/test_pace_health.py`: Health check logic
- `tests/unit/test_pace_failover.py`: Tier selection and fallback
- `tests/unit/test_pace_provenance.py`: Tagging and flag aggregation

### Integration Tests (with mocks or replay)
- `tests/integration/test_pace_odds_failover.py`: P failure → A success
- `tests/integration/test_pace_schedule_failover.py`: nflverse → ESPN
- `tests/integration/test_pace_weather_failover.py`: Visual Crossing → NOAA → Open-Meteo
- `tests/integration/test_pace_board_degraded.py`: Degraded status surfaces on board

### Contract Tests (real endpoints)
- `tests/contracts/test_espn_scoreboard.py`: ESPN scoreboard schema
- `tests/contracts/test_espn_injuries.py`: ESPN injuries schema
- `tests/contracts/test_noaa_nws.py`: NOAA forecast schema
- `tests/contracts/test_open_meteo.py`: Open-Meteo forecast schema

## Excluded Sources (Verified Inactive)

- **SportsDataIO**: Subscription inactive, expensive, redundant with Odds API
- **Action Network**: No public API access, web scraping forbidden
- **BetsAPI**: Subscription lapsed, held as contingency stub only

## Configuration

All PACE settings live in environment or `src/gbsv_nfl/pace/config.py`:
```python
PACE_ODDS_PRIMARY_KEY = os.getenv("THE_ODDS_API_KEY")
PACE_ODDS_ALTERNATE_KEY = os.getenv("THE_ODDS_API_KEY_2")
PACE_BETSAPI_ENABLED = os.getenv("PACE_BETSAPI_ENABLED", "false").lower() == "true"
PACE_HEALTH_CHECK_INTERVAL_SECONDS = 300
PACE_CIRCUIT_BREAKER_THRESHOLD = 0.5  # 50% failure rate
PACE_CIRCUIT_BREAKER_WINDOW_SECONDS = 600
```

## Operational Runbook

### When Primary Fails

1. **Automatic**: Failover manager tries Alternate within same request
2. **Telemetry**: Alert fires if tier != primary for > 10 minutes
3. **Investigation**: Check provider status page, verify API key
4. **Remediation**: Fix primary or promote alternate to primary in config

### When All Tiers Fail

1. **Emergency Fallback**: Use neutral/stale data with heavy degradation flags
2. **Block Serving**: If emergency is unsafe (e.g., stale odds > 8h), refuse to serve
3. **Manual Override**: Operator can force a tier via config if needed

### Health Dashboard

Expose `/health/pace` endpoint:
```json
{
    "domains": {
        "odds": {
            "active_tier": "primary",
            "primary_health": 1.0,
            "alternate_health": 0.95,
            "last_failover": null
        },
        "weather": {
            "active_tier": "contingency",
            "primary_health": 0.0,
            "alternate_health": 0.3,
            "contingency_health": 1.0,
            "last_failover": "2026-10-11T15:23:00Z"
        }
    }
}
```

## Versioning and ADR

This PACE plan is versioned as `pace_v1`. Any material change to tier order, health thresholds, or failover logic requires an ADR in `docs/decisions/`.

---

**Status**: Design complete, implementation in progress
**Author**: Cursor AI Agent (cursor/model-production-quality-improvements-105c)
**Date**: 2026-10-11 UTC
