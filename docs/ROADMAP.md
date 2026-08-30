# GBSV NFL Roadmap

Updated: 2026-08-30 UTC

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
- Contract, replay, leakage and invariant tests; Ruff, strict mypy, coverage and secret gates.
- Current official provider research with blockers and source-gap ranking.
- nflverse schedule ingestion through an immutable commit URL, exact-byte checksum,
  strict schema contract, documented Eastern-to-UTC normalization, canonical game and
  venue mappings, neutral-site handling, and per-game roof observations. GitHub is a
  **data URL only**; it is not the code host.
- Historical Odds API entitlement proven (`ENTITLED`, HTTP 200) and five featured
  FG snapshots backfilled (6286 inserted observations). Featured historical markets
  are only `h2h` / `spreads` / `totals`.
- Point-in-time leakage tests: post-kickoff quotes and weather never enter features.
- FG walk-forward logistic unstubbed to `walk_forward_logistic_fg_baseline` when
  ≥40 quote-complete rows exist (2025 n=108). CLV stays null without two genuine
  pre-kickoff quotes.
- Context vs combined vs market-implied families: prior-5-game scoring margin
  (not EPA), rest/div/short_week, and no-vig consensus ML as an unfitted
  moneyline forecast. Dataset window starts 2022. ECE is computed.
- Canonical bookmaker table. Live `us,eu` h2h probe 2026-08-30: **Pinnacle present**
  on NE @ SEA (27 books). Consensus prefers sharp, then lowvig, then square.
- nflverse team-week EPA adapter (`passing_epa + rushing_epa`; defense = opponent
  offense EPA allowed). Prior-season lookback. Wired into FG feature rows.
- Team-total intake uses `resolve_team`, not raw string equality.
- Live dry-run operator HTML/CSV with always-15 cells and PASS (no bet) decisions.
- Flex Consumption verify fallback: pin `AZURE_FUNCTION_NAME` and use
  `${name}.azurewebsites.net` when ARM/CLI hostname is empty.

## Authenticated access and remaining license gates

- The Odds API authenticated health/current-event probe passed with HTTP 200 and 272 preserved NFL event records.
- Live event-odds capture verified for quote date `2026-08-30` (144 observations, all 12 documented keys requested).
- Bookmaker-level coverage remains partial (`full_15_count=0`, `max_quoted_cells=13`).
- Game-level union coverage reached 15/15 for **one** upcoming game (NE @ SEA) across multiple books.
- Historical featured entitlement is proven. Historical additional/period markets are not.
- Virtual Crossing live capability probe succeeded for two resolved venues; historical-forecast entitlement remains unproven.
- xAI/Grok is configured locally but is not a canonical sports-data or odds source and has no production adapter.
- Action Network account credentials are not API authorization and will not be used for scraping or undocumented endpoints.
- Hosted Function App health/scope authenticated 200 with exactly 15 cells. Pipeline 12 verify has not yet passed end-to-end.

Keys must be supplied through ignored `.env` or process environment, never chat or source control.

## Next local engineering increments

1. Do **not** stake. Blend beats market logloss (0.623 vs 0.636) but valid CLV beat-close is still **0.489**.
2. Next: injuries / travel / weather as context-only features. Must keep blend logloss ≤ 0.623 and push CLV beat-close above 0.50.
3. Historical additional-markets probe (period/team totals) only if the event-odds historical route is entitled.
4. Book-complete 15-cell series before any staking policy.
5. Canonical venue coordinates/timezones from a separately verified source; nflverse does not supply those fields.
6. Context vs combined vs market-implied evaluation is in the model; do not treat n=108 quote-combined hit rates as edge.

## Cloud and source gates

- Azure discovery, dedicated-resource deployment, and protected `main` exist. No shared resource was repurposed.
- Code host is Azure DevOps repo `nfl_gbsv_AZDO` only. There is no GitHub product repo.
- Hosted HTTP surface is proven independently of pipeline 12. CD verify is still the remaining hosted gate.
- Complete bookmaker-level historical movement for all 15 cells remains unproven.
- No production staking until genuine two-quote CLV and book-complete cells exist.
