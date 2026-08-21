# GBSV NFL Roadmap

Updated: 2026-08-21 UTC

## Delivered locally

- Immutable NFL-only 15-cell market taxonomy.
- Typed UTC-only games, provider mappings, observations and availability states.
- Canonical aliases for all 32 current franchises and deterministic game IDs.
- The Odds API current-event boundary with raw content-addressed persistence.
- Direct-quote normalization, team-total split, malformed one-sided detection and price utilities.
- Explicit 15-cell coverage aggregation.
- Virtual Crossing UTC Timeline adapter with immutable raw persistence.
- Local silver-layer normalized-observation storage with deterministic duplicate detection.
- Machine-readable per-event/provider/bookmaker/UTC-date coverage output with all 15 cells.
- Contract, replay and invariant tests; Ruff, strict mypy, coverage and secret gates.
- Current official provider research with blockers and source-gap ranking.
- nflverse schedule ingestion through an immutable commit URL, exact-byte checksum,
  strict schema contract, documented Eastern-to-UTC normalization, canonical game and
  venue mappings, neutral-site handling, and per-game roof observations.
- A live public nflverse ingestion verified 272 records for the 2026 season, including
  eight neutral-site games. Schedule odds columns are explicitly excluded from
  direct-quote models.

## Authenticated access and remaining license gates

- The Odds API authenticated health/current-event probe passed with HTTP 200 and 272 preserved NFL event records.
- A quota-consuming live event-markets/event-odds capture is now verified and persisted for quote date `2026-08-21`.
- Latest live bookmaker/game coverage remains partial (`full_15_count=0`, `max_quoted_cells=13`) and is still a readiness blocker.
- Historical odds subscription verification and backfill remain unproven.
- Virtual Crossing live capability probe succeeded for two resolved venues; historical-forecast entitlement remains unproven.
- xAI/Grok is configured locally but is not a canonical sports-data or odds source and has no production adapter.
- Action Network account credentials are not API authorization and will not be used for scraping or undocumented endpoints.

Keys must be supplied through ignored `.env` or process environment, never chat or source control.

## Next local engineering increments

1. Resolve canonical venue coordinates and venue-local timezones from a separately
  verified source; nflverse does not supply those fields.
2. Add point-in-time dataset joins and leakage tests.
3. Add segment-aware baseline models only after genuine historical observations exist.
4. Add calibration, profitability and walk-forward evaluation with low-sample suppression.
5. Add live orchestration, line-movement/freshness features and an operator dashboard.

## Cloud and source gates

- Azure discovery, dedicated-resource deployment, post-deployment verification, Azure
  DevOps CI, and protected `main` are complete. No shared resource was repurposed.
- This schedule milestone requires no Azure mutation and consumes no commercial-provider
  quota.
- Complete bookmaker-level historical movement for all 15 cells remains unproven.
- No model phase begins until genuine point-in-time observations and leakage tests exist.
