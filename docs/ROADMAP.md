# GBSV NFL Roadmap

Updated: 2026-08-14 UTC

## Delivered locally

- Immutable NFL-only 15-cell market taxonomy.
- Typed UTC-only games, provider mappings, observations and availability states.
- Canonical aliases for all 32 current franchises and deterministic game IDs.
- The Odds API current-event boundary with raw content-addressed persistence.
- Direct-quote normalization, team-total split, malformed one-sided detection and price utilities.
- Explicit 15-cell coverage aggregation.
- Virtual Crossing UTC Timeline adapter with immutable raw persistence.
- Contract, replay and invariant tests; Ruff, strict mypy, coverage and secret gates.
- Current official provider research with blockers and source-gap ranking.

## Authenticated access and remaining license gates

- The Odds API zero-credit health/current-event probe passed with HTTP 200 and 272 preserved NFL event records.
- Live bookmaker-by-bookmaker 15-cell capture still requires a quota-consuming event-market and event-odds probe.
- Historical odds subscription verification and backfill remain unproven.
- Virtual Crossing is configured locally; current weather and historical-forecast entitlement remain unproven until probed.
- xAI/Grok is configured locally but is not a canonical sports-data or odds source and has no production adapter.
- SportsDataIO period/team-total and betting-split proof-of-concept still requires licensed API access.
- Action Network account credentials are not API authorization and will not be used for scraping or undocumented endpoints.

Keys must be supplied through ignored `.env` or process environment, never chat or source control.

## Next local engineering increments

1. Add canonical venues, roof histories and schedule-source ingestion.
2. Persist normalized observations in an analytical table with deterministic dedupe keys.
3. Produce a machine-readable 15-cell coverage report by event/book/date.
4. Add point-in-time dataset joins and leakage tests.
5. Add segment-aware baseline models only after genuine historical observations exist.
6. Add calibration, profitability and walk-forward evaluation with low-sample suppression.
7. Add live orchestration, line-movement/freshness features and an operator dashboard.

## Cloud gate

Azure and Azure DevOps inventory/discovery must occur before any provisioning. No shared resource may be modified or deleted. Deployment remains deferred until local data contracts and authenticated provider evidence pass.
