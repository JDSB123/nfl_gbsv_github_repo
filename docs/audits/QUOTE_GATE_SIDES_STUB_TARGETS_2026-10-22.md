# Quote gate, displayed-line sides, stub targets, train resume (2026-10-22)

## 1. Card gate: "two-sided market quote is missing, stale, or future-dated" on all rows
Symptom: `GET /api/nfl/fetch` DEGRADED_RESEARCH_ONLY, 210 rows blocked with the quote
reason, while the board showed fresh NE @ CHI lines (CHI -3, 50.5, ML).

Root cause (code path, reproduced in `tests/unit/test_sql_untyped_rows.py`):
- Board and card read Azure SQL through the ranked query in
  `SqlObservationStore.iter_between_utc(..., latest_timestamps_per_key=N)`, which filters
  and ranks on the typed column `quote_ts`.
- `persist()` inserted only `observation_id, provider_timestamp_date, observation_json`; the
  typed columns (`quote_ts`, bookmaker, segment, market, side, is_live) were filled by a
  separate best-effort UPDATE after the insert and again before each read. Both swallow
  failures (lock/timeout while the 15-minute capture, pipeline and snapshot writers overlap).
- A row with `quote_ts IS NULL` is invisible to the ranked read. The card's window is 8 h,
  so when the newest rows were untyped it found no quote for any game -> every row's
  `market_quote_asof_utc` was null -> serving gate "missing, stale, or future-dated" on all
  rows. The board's window is 45 days, so it still found older typed rows and displayed
  lines (for BAL @ BUF the displayed quote is from 2026-09-10).
- Evidence: App Insights retains telemetry only from ~21:45 UTC today; the 22:10 UTC
  default/168 h snapshots were 842,120 bytes vs 1,031,161 bytes at 22:40 UTC for the same
  slate (quote fields absent), and the 22:40 card is fully quoted (4,908 observations,
  NE @ CHI quotes 21:58 UTC, ages 45 min). Direct SQL inspection from the box is blocked by
  the SQL firewall (not changed). Timezone handling checked: quote stamps are tz-aware UTC
  end to end (`_utc` rejects naive stamps, SQL uses datetimeoffset + style 127); no
  home/away pairing or future-dated rows were implicated in the current card.

Fix:
- `persist()` writes the typed columns in the same MERGE (values identical to the
  `JSON_VALUE` projection), so new rows are never untyped.
- The ranked read also returns any rows of the requested games/dates whose `quote_ts` is
  still NULL (index seek on game_id + provider_timestamp_date), filtered by the same window
  and kept contiguous per game; a warning logs how many were needed.
- The serving gate now names the failing check: `missing`, `stale (older than 8h)`, or
  `future-dated` instead of one combined phrase.

## 2. Stub-quality targets (home_win, home_win_1h, home_win_1q, over_1q, away_team_total_1q)
Derivation: the card's existing stats-only derivation (FG: `platt_margin_2018_2022` on the
stats_ensemble_v5_joint margin; 1H/1Q: segment score distribution). Refits were tuned on
walk-forward folds 2018-2022 (stats predictions walk-forward from 2015 data), frozen on
2017-2022, and tested once on 2023-2025 and 2026. Reproduce:
`.venv/bin/python scripts/research/stub_targets_20261022/backtest.py` (inputs documented in
`data.py`; results in `results.json`).

Columns: shipped (current) derivation / tuned refit / naive (base rate or training mean) /
market-anchored stub artifact vs shipped on the same games / no-vig close (FG only).
Metric pairs: classification log loss / Brier; regression discrete NLL / MAE.

| Target | Period | n | Shipped | Refit | Naive | Stub vs shipped | No-vig close |
|---|---|---|---|---|---|---|---|
| home_win | tune 2018 2022 | 1365 | 0.6253 / 0.2178 | 0.6262 / 0.2182 | 0.6899 / 0.2484 | 0.6109 vs 0.6293 | 0.6106 |
| home_win | holdout 2023 2025 | 854 | 0.6326 / 0.2210 | 0.6328 / 0.2211 | 0.6883 / 0.2476 | 0.6102 vs 0.6338 | 0.6105 |
| home_win | holdout 2026 | 78 | 0.6256 / 0.2190 | 0.6256 / 0.2191 | 0.6926 / 0.2497 | 0.6458 vs 0.6193 | 0.6446 |
| home_win_1h | tune 2018 2022 | 1264 | 0.6601 / 0.2338 | 0.6607 / 0.2338 | 0.6900 / 0.2484 | n/a |  |
| home_win_1h | holdout 2023 2025 | 801 | 0.6513 / 0.2298 | 0.6497 / 0.2290 | 0.6885 / 0.2477 | n/a |  |
| home_win_1h | holdout 2026 | 73 | 0.6402 / 0.2250 | 0.6380 / 0.2239 | 0.6860 / 0.2464 | n/a |  |
| home_win_1q | tune 2018 2022 | 1090 | 0.6805 / 0.2438 | 0.6832 / 0.2451 | 0.6890 / 0.2479 | n/a |  |
| home_win_1q | holdout 2023 2025 | 673 | 0.6717 / 0.2395 | 0.6724 / 0.2399 | 0.6924 / 0.2496 | n/a |  |
| home_win_1q | holdout 2026 | 59 | 0.6537 / 0.2307 | 0.6531 / 0.2304 | 0.6691 / 0.2380 | n/a |  |
| over_1q | tune 2018 2022 | 1372 | 3.1365 / 4.5264 | 3.1409 / 4.5163 | 3.1488 / 4.5962 | 3.1547 vs 3.1453 |  |
| over_1q | holdout 2023 2025 | 855 | 3.1212 / 4.3894 | 3.1251 / 4.3788 | 3.1256 / 4.4153 | 3.1202 vs 3.1216 |  |
| over_1q | holdout 2026 | 79 | 3.1292 / 4.4814 | 3.1383 / 4.5142 | 3.1161 / 4.4099 | 3.1457 vs 3.1499 |  |
| away_team_total_1q | tune 2018 2022 | 1372 | 2.8909 / 3.6232 | 2.8982 / 3.6392 | 2.8979 / 3.7200 | 2.9095 vs 2.9095 |  |
| away_team_total_1q | holdout 2023 2025 | 855 | 2.8316 / 3.3790 | 2.8360 / 3.4041 | 2.8424 / 3.4700 | 2.8407 vs 2.8361 |  |
| away_team_total_1q | holdout 2026 | 79 | 2.7994 / 3.3978 | 2.8116 / 3.4472 | 2.8100 / 3.4641 | 2.8884 vs 2.8285 |  |

Outcome:
- home_win, home_win_1h, home_win_1q, away_team_total_1q: shipped derivation beats the naive
  baseline on 2023-2025 and the 2026 holdout; refits did not beat it (1H Platt refit gained
  0.0016 log loss, not shipped so the card's 1H win prob stays coherent with the displayed
  1H score). Card quality -> `stats_derived_validated_v1`,
  status `VALIDATED_ACCURACY_UNPROVEN_VS_MARKET`: probability and edge are shown, decision is
  PASS, never LEAN/BET. FG home_win is worse than the no-vig close on 2023-2025 (0.634 vs
  0.611 log loss), so it is not promoted against the market.
- over_1q: NOT shipped. 2026 holdout worse than the training mean (NLL 3.129 vs 3.116, MAE
  4.48 vs 4.41); stays `stats_identity_revalidation_stub`.
- 1H/1Q backtest uses FG-share segment scores; the board's direct 1H/1Q model
  (`stats_segment_ridge_v1`) has its own 2023-25/2026 results in
  SEGMENT_STATS_MODEL_2026-10-20.md (beats league-average naive except 1Q total 2026).

## 3. Sides for every displayed line
`pipeline/board_sides.py` runs after stale-edge suppression: FG and 1H/1Q rows publish
`best_edge_side`, `moneyline_best_edge_side`, `{home,away}_team_total_best_edge_side` plus
`spread_side/total_side/moneyline_side` from predicted score vs displayed line, with
`*_basis` = `edge` | `projection_vs_line` | `no_line` | `no_prediction`. Edges and fire stay
withheld where they were. No line -> `no_line`; never a default home side.

## 4. Train resume and status
- Refresh slots now call `_schedule_train_resume` like kickoff/daily windows, so a
  bootstrap train that defers at its budget is resumed.
- `/api/pipeline/status` `last_daily_run` counts any training run (`train_models: true`,
  `daily*`, `*-bootstrap`), including kickoff-bootstrap and post-game retrains.

Tests: test_sql_untyped_rows.py, test_quote_gate_reasons.py, test_board_sides.py,
test_stats_derived_targets.py, test_refresh_schedule.py, test_pipeline_run_status.py,
contracts/test_nfl_dashboard_contract.py.
