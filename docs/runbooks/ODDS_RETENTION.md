# Runbook: odds retention (archive + purge old odds rows)

Decision record: `docs/decisions/ADR_ODDS_RETENTION.md`. Code:
`src/gbsv_nfl/storage/odds_retention.py`.

## When

- Alert `nfl-gbsv-odds-db-storage-90pct` fired, or
- routinely, when data space used is above about 80% (Azure portal → SQL database → Overview,
  or the `storage_percent` metric).

Avoid live game windows: the run is IO-heavy on the 1-vCore serverless database.

## Run

The kind runs on the train Container Apps Job (`azcaj-train-w4mvyt43ca5us`, 3 h timeout) with an
args override. The override must repeat the container name (`nfl-batch`) and the job's current
image.

1. Get the current image:
   `GET .../Microsoft.App/jobs/azcaj-train-w4mvyt43ca5us?api-version=2024-03-01`, then read
   `properties.template.containers[0].image`.
2. **Dry run** (no archive, no delete):

   ```
   POST .../Microsoft.App/jobs/azcaj-train-w4mvyt43ca5us/start?api-version=2024-03-01
   {"containers":[{"name":"nfl-batch","image":"<image>",
     "command":["python","-m","gbsv_nfl.batch_job"],"args":["odds-retention"]}]}
   ```

   Read the `ODDS_RETENTION:` and `ODDS_RETENTION_PLAN` lines in App Insights `traces`, or the
   plan blob `archive/odds_observations/v1/plans/<run_id>.json`.
3. **Apply.** Use the same call with
   `"args":["odds-retention","--apply","--max-minutes","150"]`. Add `"--max-games","5"` for a
   first, small pass. Re-run until the plan shows `eligible_games=0`.
4. **Verify.**
   - The manifest `archive/odds_observations/v1/manifests/<run_id>.json` has `failures: 0` and
     every result `verified: true`.
   - The `storage` metric for the database falls over the next hour (ghost cleanup).
   - The next odds pull succeeds, and the board and card stay fresh.

## Failure handling

- A failed game is rolled back and keeps every row, and the run continues with the next game.
  The job exits 1 when any game failed, and `ODDS_RETENTION_GAME_FAILED game=...` names the
  game.
- `--max-minutes` stops before the next game, never mid-delete. Re-run to resume.

## Restore a game

Each archive line holds `observation_id`, `provider_timestamp_date`, `created_at` and the
original `observation_json`. Insert them back into `odds_observations` with those values. The
typed columns are filled from the JSON by `_fill_typed_for_games` on the next board read.

## Do not

- Run `admin_sql_migrate action=migrate` after a purge. It returns 409 by design, because it
  would re-insert purged pre-cutover rows from the frozen SQLite snapshot.
- Lower `RETENTION_DAYS_AFTER_KICKOFF` below 14. Post-game closing reads up to 10 days after
  kickoff.
