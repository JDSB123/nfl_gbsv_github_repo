# ADR: FG score-model v0 keep rule

Date: 2026-08-31 UTC

## Decision
Register a leakage-safe walk-forward score model before reading its metrics.

## Keep rule
Walk-forward 2025 MAE on `home_score` and `away_score` must be strictly lower
than the league-mean baseline MAE on the same split.

## Non-goals
- Not a staking policy.
- Team-total cells stay `UNAVAILABLE`.
- Derived implied totals/spreads must not be labeled as sportsbook quotes.
- 1Q/1H scores are not targets for v0.

## Command
`uv run gbsv-nfl models evaluate-score --season 2025`
