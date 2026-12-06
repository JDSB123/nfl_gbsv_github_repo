# ADR: Odds observation retention (archive, then purge from Azure SQL)

Status: accepted (owner decision 2026-12-06: "Archive and purge old odds"). Rule id
`odds_retention_v1_2026_12_06`.

## Context

`gbsv-nfl-observations` (GP_S_Gen5_1 serverless, Azure free offer) has a 32 GB data cap.
Data space used was 29.5 GB on 2026-12-06. It grew from 21.5 GB on 2026-11-22, about
0.6–0.7 GB a day. Every hourly odds pull writes a full snapshot of about 220 rows per game,
so a game quoted for two weeks holds about 74k rows. At that rate the cap is reached around
2026-12-13. Once full, inserts fail, odds go stale, and the board and card stop moving.
Nothing deleted or archived rows before this ADR.

The owner was offered three options: leave the free offer and raise the cap (paid storage),
archive and purge, or both. The owner chose archive and purge.

## Who reads old rows (read-path audit, 2026-12-06)

| Reader | Window |
|---|---|
| Board (`run_prediction_board`) | Upcoming games only; 45-day lookback, latest 2 timestamps per key |
| Pick card, readiness, `GET predict`, selfcheck | Upcoming games; 6–8 h |
| Post-game closing (`post_game_enrichment_timer`, daily 09:45 UTC) | FINAL games with kickoff in the last **10** days; reads that game's rows to set the ledger close, which is then frozen (`closing_source="observations"`) |
| Weekly refit, PIT replay, model health, grading, live CLV | **No SQL** (nflverse files, ledger, archived boards) |
| Retired Stack B `build_dataset`, CLI reports | Old rows; not run in production |

So once a game's kickoff is more than 10 days old, production never reads its rows from SQL
again.

## Decision

An operator-started batch kind `odds-retention` (`src/gbsv_nfl/storage/odds_retention.py`,
`src/gbsv_nfl/batch/odds_retention_job.py`) runs on the train Container Apps Job:

1. **Eligibility (fail closed).** Production game ids are canonical (`nfl-<uuid5>`), so a
   game's season and kickoff come only from the nflverse schedule. A game is eligible only if
   its id is in a loaded schedule, with a timezone-aware kickoff at least **14 days** before
   now (the 10 days that post-game closing reads, plus 4 days of margin). The schedules loaded
   are the provider-date year and the year before it, for every game. NULL ids, and ids not in
   any loaded schedule (including seasons whose schedule failed to load), are kept and
   reported. The window cannot be set below 14 in code.
2. **Lossless archive.** Every stored column except the derived ones (`game_id` and the typed
   columns are recomputed from `observation_json`) goes to one gzip JSON-lines blob per game
   and run: `archive/odds_observations/v1/season=<S>/<game_id>/<run_id>.jsonl.gz`. Those
   columns are `observation_id`, `provider_timestamp_date`, `created_at` (UTC, with an
   explicit offset) and the original `observation_json` string, byte for byte. Each blob is
   created with a conditional "must not exist" write, so an archive is never overwritten.
   Run ids carry a random suffix.
3. **Verify before delete.** The blob is downloaded and checked for sha256, row count, the exact
   observation-id set, and that every payload still parses. Any mismatch stops that game with
   nothing deleted.
4. **Delete only archived ids,** 1,000 per statement, one transaction each. A row written after
   the read is never deleted unarchived. If a chunk fails after others committed, the game is
   reported `partial` with the exact `rows_deleted`. Every deleted row is already in the
   verified archive, and a re-run finishes the game.
5. **Dry run by default.** It writes a plan (`archive/odds_observations/v1/plans/<run_id>.json`).
   An apply run first writes a mandatory `manifests/<run_id>.started.json` marker (no marker,
   no delete). It then writes a manifest (`.../manifests/<run_id>.json`) after every game. A
   failed manifest write fails the run (exit 1). Both log one `ODDS_RETENTION:` line. A run is
   bounded by `--max-games` and `--max-minutes`, and a re-run resumes.

Guards and monitoring:

- SQLite → SQL re-migration (`admin_sql_migrate action=migrate` and
  `scripts/migrate_sqlite_to_sql.py`) refuses once any apply marker or manifest exists, since
  it would re-insert purged pre-cutover rows. It also refuses when that state can't be read
  (it fails closed). `dry_run` and an explicit `allow_after_retention` override still work.
- The app never hydrates `archive/` into its data directory (`_HYDRATE_SKIP_PREFIXES`).
- Metric alert `nfl-gbsv-odds-db-storage-90pct` (`infra/log_alerts.bicep`, applied on every
  deploy) pages when data space used exceeds 90%.

Deleted space is reused by new inserts. No shrink is needed.

## Consequences

- Restoring a game means re-inserting its archive lines. The archive columns are the table's own
  columns.
- If the post-game timer fails for more than 14 days, a game can be purged before its close is
  set. Model health already alerts on `FG_GRADING_LAG`.
- Nothing reads the archive automatically. The CLI observation export and the retired
  Stack B `build_dataset` read SQL only, so after a purge they no longer see purged games.
  Re-enabling Stack B, or exporting old games, would need those reads pointed at the archive.
- The run is manual for now. Making it a scheduled weekly job is a follow-up, once the first
  purge has been observed.

## Not chosen

- **Raising the cap (leaving the free offer).** Not chosen by the owner; it remains the fastest
  fallback if the purge cannot keep up.
- **Storing only changed quotes.** It would change freshness semantics, because a repeated
  observation is the evidence that a quote is still live.
