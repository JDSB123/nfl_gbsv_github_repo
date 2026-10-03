# GBSV NFL Roadmap

Updated: 2026-10-03 UTC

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
- Historical featured entitlement is proven. Historical additional/period markets are not a trained 1Q/team-total family.
- Virtual Crossing live capability probe succeeded for two resolved venues; historical-forecast entitlement remains unproven.
- xAI/Grok is configured locally but is not a canonical sports-data or odds source and has no production adapter.
- Action Network account credentials are not API authorization and will not be used for scraping or undocumented endpoints.

Keys must be supplied through ignored `.env` or process environment, never chat or source control.

## Prediction factory (2026-08-31, hosted 2026-09-08)

- Versioned 15-cell board: `uv run gbsv-nfl pipeline board --season 2026 --capture-limit 0`
- Book × cell coverage matrix: `uv run gbsv-nfl reports coverage-matrix`
- Grading: `uv run gbsv-nfl pipeline grade --board <board.json> --fg-home N --fg-away N`
- Hosted `/api/predictions` returns latest board metadata or explicit UNAVAILABLE
- **The only production paid capture is `/fetch/nfl`.** Health, scope, predictions, and picks routes never capture.
- No TimerTrigger is registered in `function_app.py`; scheduled capture is intentionally absent (paid calls stay operator-initiated). `GBSV_NFL_ENABLE_BOARD_TIMER` is reserved and currently has no effect.
- FG score-model v0 keep rule registered; team totals stay UNAVAILABLE as trained families
- Staking policy remains PASS
- Hosted pipeline **nfl-gbsv-ci 2435** (SHA `a0907bf`) Validate → Deploy → Verify succeeded 2026-09-08. Verify did not invoke `/fetch/nfl`.
- Hosted pipeline **nfl-gbsv-ci 3157** (build `20261003.2`, SHA `51e6823`) Validate → Deploy Non-Production → Verify Non-Production → Rollback Gate (skipped, healthy) succeeded 2026-10-03 to function `azfnw4mvyt43ca5us` in `nfl_gbsv_v1.26_az_rg`. That commit added: configurable Odds API `--regions` with fail-fast `validate_regions` settings validation (default `us`, no shared-quota drift), Central-time display-only labels on pick cards (UTC stays source of truth; naive inputs rejected), and removal of unused period-scoring feature helpers. No other sport's pipeline or resource was touched.

## Next local engineering increments

1. **FG moneyline (`home_win`) does NOT beat market. Stub (do not stake).** Latest walk-forward retrain (`data/pipeline/2026-09-30`): model logloss 0.610 vs no-vig market 0.608 → `skill_vs_market` = -0.004. It beats the constant training-rate baseline (skill +0.113) but loses to the market, so the promotion gate correctly holds it at `walk_forward_logistic_stub`. The earlier "0.623 beats 0.636" claim is superseded; the time-decay weighting + hack-removal changes left it just short of the market.
2. **1H moneyline (`home_win_1h`) is the only required target that beats market. Do not stake.** Model logloss 0.650 vs market 0.652 → `skill_vs_market` = +0.003 (candidate). The margin is thin; context features (travel, injury, temp) provide the edge.
3. nflverse PBP period scores are labels only. 1Q models stay out. FG scores are never substituted for missing 1H/1Q scores.
4. Sparse travel/injury/temp are now wired into the fitted context, reversing earlier baseline bake-off failures.

## Cloud and source gates

- Azure discovery, dedicated-resource deployment, and protected `main` exist. No shared resource was repurposed.
- Code host is Azure DevOps repo `nfl_gbsv_AZDO` only. There is no GitHub product repo.
- Hosted HTTP surface is live: `/fetch/nfl` is the only paid path; health/scope/predictions are read-only; CD verify of pipeline 2435 passed.
- Complete bookmaker-level historical movement for all 15 cells is partially proven. Historical Odds API backfills successfully imported ~35,000 observations for the start of the 2026 season.
- No production staking until genuine two-quote CLV beat-close > 0.50 and book-complete cells exist. Currently, FG Spread CLV beat-close has jumped to 0.364 with the new historical data.
