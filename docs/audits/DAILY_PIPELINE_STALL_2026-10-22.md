# Daily pipeline not completing (2026-10-22)

## Symptom
`/api/pipeline/status` reported `last_daily_run` = 2026-10-14. The Oct 22 03:30 UTC
(10:30 PM CT) daily train deferred, and its resume request `20261022T033000Z-266cdbbc`
never wrote a completion.

## Evidence (blob storage, read-only)
- 03:30 UTC daily window: building training rows took ~35 min (`rows.pkl.gz` 04:05),
  5 targets fit, then the 40-min train budget raised `TrainDeferred` (by design) and a
  resume request was queued (pending blob 04:10).
- 04:30 UTC the resume was claimed (`status: running`, started 04:30:00).
- 04:37:10 the train checkpoint `state.json` shows `completed: true`, all 15 targets,
  `completed_run_id 20261022T043000Z`: training finished.
- Nothing after that: no idempotency record for 2026-10-22 until today's 12:30 PM CT
  manual run, and the request status is still `running` 9+ hours later.
- After training, the run does post-game enrichment and an in-pipeline board rebuild
  before it records completion. At 04:37 UTC production was still on 72b3bb26, whose
  board reads hit the `odds_observations` full-scan bug fixed in PR 973 (board builds
  >1 h). The worker died (2 h function timeout / recycle) before writing a status.
  App Insights only retains telemetry from 17:00 UTC today, so the exact kill reason
  cannot be read from logs.

## Root causes
1. **No recovery for a dead worker.** A request stuck in `running` was never retried
   or failed; the queue skipped it forever.
2. **Status hid daily runs.** `pipeline/<date>/pipeline_run.json` is one file per
   date; any later same-day kickoff/predict run overwrites the daily record, so
   `last_daily_run` stayed at the last date with no later run (Oct 14).
3. The trigger for the death (board rebuild hang) was fixed by PR 973 (deployed in
   966d18dd today; board rebuild now ~90 s, full predict run 4 min).

## Fix
- `run_requests.claim_next_request`: a request `running` for longer than 2 h 15 min
  (beyond `functionTimeout`) is reclaimed (max 2 reclaims, then `failed` with a
  reason). A resumed train restarts from the blob checkpoint, so it finishes quickly.
- `model_pipeline`: train runs also write `pipeline_run_daily.json`, published with
  the artifact bundle; `run_status` reads it so `last_daily_run` is truthful.
- Tests: `test_stale_running_request_is_reclaimed_then_abandoned`,
  `test_daily_record_survives_later_kickoff_run_same_day`.
