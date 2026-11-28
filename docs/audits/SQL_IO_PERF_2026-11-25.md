# NFL batch slowness: root cause and fix (2026-11-25)

Status: code fix shipped (this PR). No infra change; ACA not required for this fix.

## Measured (14 days, times ET)
- Function app `azfnw4mvyt43ca5us`: Flex Consumption, Python 3.14, 2048 MB instances,
  max 40, `functionTimeout` 02:00:00.
- SQL `gbsv-nfl-observations`: serverless GP_S_Gen5, 1 vCore max (min 0.5), 23.1 GB data,
  about 3 GB memory. CPU averages 2.7%. **Physical data reads reach the cap (max >= 90%) in
  336 of 336 hours** and average >= 50% in 115 hours. The bottleneck is I/O, not CPU.
- The clustered key is a hash (`observation_id`), so any per-row lookup is a random page
  read. Rows of one game or one time window are spread across all 23 GB.
- Request durations p50 / p90 / max (s): post-game 3744 / 4837 / 5072; odds ingestion
  238 / 2158 / 4919; picks snapshot 319 / 1334 / 5246; model pipeline p99 927, max 4055.
- Top SQL statements in 24 h (Query Performance Insight, by duration): readiness typed join
  8556 s (52 runs, about 165 s each); post-game per-game full read 4793 s (23 runs, about
  208 s each); board reduced reads 6483 s; window materialisation for the freshness check
  1809 s (about 300 s each).

## Where the time went
| Path | Before | Cause |
|---|---|---|
| Model pipeline refresh (17:00 run, 598 s) | 462 s on "Found 33015 recent odds observations" | `check_odds_freshness` loaded 4 h of quotes (every row of the UTC date) just to test whether any exist |
| Picks snapshot (17:40 run, 367 s) | readiness 188 s, hydrate 31 s + 26 s, card 108 s | readiness joined about 60k window rows back to the table for `game_id` and the JSON `provider`; the picks hydrate listed all 84k blobs (17 pages) twice |
| Post-game (04:45, 75-80 min) | about 220-330 s per game | each completed game's quote history was read, but every Nov record is a blocked `N/A` cell with no price, which can never take a closing line |
| Odds ingestion | about 10-14 min, up to 66 min at 05:00 | contention with the above, plus a per-event `UPDATE ... WHERE date IN (today) AND quote_ts IS NULL` that could only rewrite NULL with NULL (the MERGE already writes the typed columns) |
| Training | dataset 1755 s, then 15 targets x about 42 s | per-game reads of quote history for games not in the obs cache, on the same saturated DB; budget 2430 s, so runs defer |

## Fixes (exact results, fewer reads)
1. `count_between_utc`: an index-range `COUNT_BIG` on the quote_ts index, plus untyped rows
   read from JSON. `check_odds_freshness` counts instead of materialising.
2. Readiness: a covered window read on the quote_ts index (`observation_id`, book, segment,
   market, ts). `observation_id -> (game_id, provider)` cannot change because rows are insert-only, so only ids not
   seen before are looked up (one OPENJSON seek batch). The map is kept in memory and in the
   blob `cache/readiness_obs_ids/v1.json.gz`. Any missing identity falls back to the canonical
   join.
3. The picks hydrate lists only the prefixes it can select (`PICKS_LIST_PREFIXES`).
4. Post-game reads a game's quotes only when `closing_quotes_needed` (a known or
   reconstructible side, not already closed). Grading is unchanged.
5. `persist` no longer runs the no-op post-insert fill when the MERGE wrote the typed columns.
   It logs `SQL_PERSIST` rows and elapsed time per write.

Unchanged: freshness limits, staking, gates, training logic, schedules, paid capture volume.

## Contention and deferral
All timers share one 1-vCore I/O budget. 04:40-05:10 ET overlapped the picks snapshot,
post-game and the 05:00 odds capture, at 64-93% data I/O. Training deferred because the
dataset build waited on the same I/O. Removing the reads above clears that overlap.
Compute is not the limit: the model predicts in about 4 s, and a training target takes about 42 s
of CPU.

## ACA
NCAAF (10 jobs), NCAAM (4) and MLB (3) already run Container Apps Jobs, each with its own
environment and ACR. Moving NFL batch to ACA would not reduce SQL I/O, the measured
bottleneck, so it is not part of this fix. See the PR description for the optional plan.
