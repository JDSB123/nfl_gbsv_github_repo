# Runbook: live CLV from the bet ledger

Read-only. It reads the board-published bet ledger and never writes to it. It is not wired
into any promotion gate and never changes staking. The daily model health report
(`models/health/latest.json`, `docs/runbooks/MODEL_LIFECYCLE.md`) reuses the same ledger CLV
(`same_book_two_sided_v2`, frozen first entry) signed to each fire's side; its pre-registered
fire-status rule labels markets FIRE_RESEARCH / FIRE_VALIDATED / FIRE_SUSPENDED, still without
touching staking.

## Command

```bash
uv run gbsv-nfl reports live-clv \
  --season 2026 \
  --population picks \
  --output docs/audits/live_clv/$(date -u +%F)/live_clv.json \
  --markdown docs/audits/live_clv/$(date -u +%F)/LIVE_CLV.md
```

- **Ledger:** the blob ledger `tracking/bet_ledger.sqlite3` when blob storage is configured
  (`AzureWebJobsStorage__accountName`), otherwise `<GBSV_NFL_DATA_DIR>/tracking/bet_ledger.sqlite3`.
  A missing ledger is an error (exit 2), never an empty report.
- **`--population`:**
  - `picks` (default): BET + LEAN cells;
  - `bets`: BET only;
  - `quoted`: every cell with an entry quote, PASS included;
  - `all`: unquoted cells too.
- **`--as-of`:** a timezone-aware ISO instant, default now. A game that kicks off later is
  `pending`: it is counted but left out of the statistics, because its close is not final.
- **`--bootstrap-samples` / `--seed`:** the 95% percentile-bootstrap CI of the mean. It is
  seeded per group, so a re-run on the same ledger gives the same numbers.

## What it reports

These groups: `overall`, `by_segment_market` (all 15 cells, even empty ones), `by_week`
(`<season>-W<week>`) and `by_kind` (bet / lean / quoted_pass).

Each group has:
- `published`, `pending` and `eligible` counts;
- `no_vig_probability`: the ledger's `clv_probability`. This is the selected side's closing
  two-sided no-vig probability minus its entry probability, at the same book and the same
  line. It is a fraction; the `*_pp` fields give percentage points.
- `line_points`: the ledger's `clv_points`, line movement in the bettor's favour. Moneylines
  have none.
- For each metric: `n`, `mean`, `median`, `stdev`, `se`, `share_positive` / `share_zero` /
  `share_negative`, and `ci_low` / `ci_high`.
- `coverage`: how many records lack a comparable close, and why (`missing_reasons`), plus
  `closing_source` (`observations` or the provisional `board_last_publish`).

CLV is the ledger's own `same_book_two_sided_v2` value, after the ledger's
`dedupe_game_market` (the frozen first entry for each game and cell). The report adds no
CLV definition of its own.

## Related commands

- `uv run gbsv-nfl reports clv`: the ledger's `compute_clv_summary` overall and per
  segment x market. With `--population all`, the overall numbers match `api/tracking/summary`.
  `--pipeline-dir <run>` is the legacy Stack B report.
- `uv run gbsv-nfl reports grade-picks`: settles emitted leans against realized scores, FG
  from the nflverse schedule and 1H/1Q from nflverse play-by-play. `--features` is the
  legacy Stack B input.
