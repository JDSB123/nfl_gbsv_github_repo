# Runbook: odds retention (archive + purge old odds rows)

Decision record: `docs/decisions/ADR_ODDS_RETENTION.md`. Code:
`src/gbsv_nfl/storage/odds_retention.py`.

## When

- Alert `nfl-gbsv-odds-db-storage-90pct` fired, or
- routinely, when data space used is above about 80% (Azure portal → SQL database → Overview,
  or the `storage_percent` metric).

Avoid live game windows: the run is IO-heavy on the 1-vCore serverless database.

## Run

The kind runs on the train Container Apps Job (`azcaj-train-w4mvyt43ca5us`, 3 h timeout) with a
template override. A start override **replaces** the job template, so send the job's whole
current template and change only the container's `command` and `args`. A partial override
drops the image, the resources and the env (SQL and storage settings, managed identity client
id).

1. Get the current template:
   `GET .../Microsoft.App/jobs/azcaj-train-w4mvyt43ca5us?api-version=2024-03-01`, then copy
   `properties.template` as is: `containers` (image, resources, env, probes),
   `initContainers` and `volumes`.
2. **Dry run** (no archive, no delete). In the copied template, set
   `containers[0].command` to `["python","-m","gbsv_nfl.batch_job"]` and `containers[0].args`
   to `["odds-retention"]`. Then send it:

   ```
   POST .../Microsoft.App/jobs/azcaj-train-w4mvyt43ca5us/start?api-version=2024-03-01
   <the copied properties.template, with only command and args changed>
   ```

   Read the `ODDS_RETENTION:` and `ODDS_RETENTION_PLAN` lines in App Insights `traces`, or the
   plan blob `archive/odds_observations/v1/plans/<run_id>.json`. Check `seasons_loaded` and
   the `not_in_schedule` count: a game is eligible only when its season's schedule loaded.
3. **Apply.** Use the same call with
   `args` = `["odds-retention","--apply","--max-minutes","120"]`. Add `"--max-games","5"` for a
   first, small pass. Re-run until the plan shows `eligible_games=0`. 120 is the cap: the
   budget is checked only between games, and the job's replica timeout is 180 min.
4. **Verify.**
   - The manifest `archive/odds_observations/v1/manifests/<run_id>.json` has `failures: 0`,
     `manifest_failures: 0`, and every result `status: done` with `verified: true`.
   - The `storage` metric for the database falls over the next hour (ghost cleanup).
   - The next odds pull succeeds, and the board and card stay fresh.

## Failure handling

- The job exits 1 when any game failed or any manifest write failed.
  `ODDS_RETENTION_GAME_FAILED game=... status=...` names the game.
- `status: failed`: nothing was deleted for that game (read, upload or verification failed).
  The run continues with the next game.
- `status: partial`: the archive was verified, then a delete chunk failed after some chunks
  were committed. `rows_deleted` is exact. Every deleted row is in the verified archive named
  by `archive_blob`. Re-run: the next run archives the remaining rows to a new blob and
  deletes them.
- Before the first delete, an apply run writes `manifests/<run_id>.started.json`. If that
  write fails, the run stops with nothing deleted.
- `--max-minutes` stops before the next game, never mid-delete. Re-run to resume.
- Every SQL statement on the retention connection has a 600 s timeout. A stalled read or
  delete fails that game (`failed` or `partial`, exact counts) and the run moves on, instead of
  hanging until the 180-min replica timeout kills the container with no summary. On
  2026-12-07 a 150-minute run stalled on one delete chunk and was killed that way; the
  uncommitted chunk rolled back and the next run finished the game.
- An execution with status `Failed` and no `ODDS_RETENTION:` line was killed by the platform.
  Nothing is lost: committed chunks are in that run's verified archive, the open chunk rolls
  back, and a re-run archives the remaining rows to a new blob.

## Restore a game

Each archive line holds `observation_id`, `provider_timestamp_date`, `created_at` (UTC, with
an explicit `+00:00`) and the original `observation_json`. Insert them back into `odds_observations` with those values. The
typed columns are filled from the JSON by `_fill_typed_for_games` on the next board read.

## Do not

- Run `admin_sql_migrate action=migrate` or `scripts/migrate_sqlite_to_sql.py` after a purge.
  Both refuse by design (HTTP 409 / exit 1), because they would re-insert purged pre-cutover
  rows from the frozen SQLite snapshot. They also refuse when the retention state can't be
  read (`odds_retention_state_unverifiable`: no blob container, or the listing failed). The
  overrides are `allow_after_retention=true` and `--allow-after-retention`.
- Lower `RETENTION_DAYS_AFTER_KICKOFF` below 14. Post-game closing reads up to 10 days after
  kickoff.
