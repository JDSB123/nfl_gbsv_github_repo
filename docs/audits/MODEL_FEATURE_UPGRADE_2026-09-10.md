# Model Feature Upgrade - 2026-09-10

## Scope

Upgraded the money line research model from a three-feature baseline to a richer point-in-time candidate model while keeping official staking locked to `PASS`.

## Active Model Inputs

- Core schedule context: `rest_diff`, `div_game`, `short_week`.
- Direct market features when available: `consensus_home_ml`, `consensus_away_ml`, `consensus_spread`, `consensus_total`.
- Team form: rolling offensive and defensive EPA windows 3, 5, and 8; rolling CPOE window 5.
- Prior-week injury context: home/away skill-position out counts and QB-out flags.
- Prior head-to-head context: home-team prior H2H win percentage and prior H2H game count.
- Weather placeholders remain present as `temp` and `wind`; current dataset still has no normalized weather observations, so these stay missing.
- Referee features are not active because no referee feed/source has been validated.

Missing optional features are retained as explicit missingness indicators and imputed from prior-fold training data only.

## Proof

- Full local gates: Ruff pass, type check pass, test suite `185 passed`, secret scan `0 findings`.
- Upgraded dry-run command: `uv run gbsv-nfl pipeline weekly-dry-run --season 2026`.
- Model quality artifact: `candidate_v2_context_market_injury_h2h`, blockers `[]`, prediction count `541`.
- Feature artifact rows: `557` total with `272` future 2026 rows.
- Future 2026 prediction rows: `272`.
- Maximum active fold feature count: `43` after sparse-feature filtering and missingness expansion.
- Fresh readiness after regeneration: `ready=true`, selected quote date `2026-09-10`, games covered `233`, full 15-cell groups `5`.
- Operational 24-hour pick card remains no-stake: `staking_policy=PASS`, `official_bet_count=0`, `tracking_lean_count=0`.

## Limits

- The pick card is still money line-only for official card output.
- The research score model remains separate and does not drive picks.
- Referee features are intentionally absent pending a validated feed.
- Weather features are wired in the schema but currently missing in the normalized dataset.