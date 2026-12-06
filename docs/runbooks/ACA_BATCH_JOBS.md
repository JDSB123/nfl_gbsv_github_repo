# NFL batch compute on Container Apps Jobs

Owner-approved 2026-11-25 7:43 PM ET ("Move training and model runs to Container Apps").

## What runs where

| Piece | Where | Notes |
| --- | --- | --- |
| Timers, HTTP API, odds capture, post-game | Function App `azfnw4mvyt43ca5us` | unchanged |
| Model runs (15-min scoring tick) | `azcaj-model-w4mvyt43ca5us` (1 vCPU / 2 GiB, 1 h timeout) | when `NFL_BATCH_RUNNER=aca` |
| Training (hourly :20 tick) | `azcaj-train-w4mvyt43ca5us` (2 vCPU / 4 GiB, 3 h timeout, `GBSV_NFL_TRAIN_BUDGET_MINUTES=170`) | when `NFL_BATCH_RUNNER=aca` |
| Weekly shadow refit (Tue 12:17 UTC, `model_refit_timer`) | `azcaj-train-w4mvyt43ca5us`, container args `refit` while Stack B is retired (`stackBEnabled=false`); `train` again when Stack B is re-enabled | started regardless of `NFL_BATCH_RUNNER` (never in-process); `GBSV_NFL_REFIT_ENABLED=false` on the Function App stops it. See `docs/runbooks/MODEL_LIFECYCLE.md` |
| Image | `azcrw4mvyt43ca5us.azurecr.io/nfl-batch:<commit sha>` (ACR Basic) | built by pipeline 12 |
| Environment | `azcaew4mvyt43ca5us` (Consumption, logs to `azlogw4mvyt43ca5us`) | |

`NFL_BATCH_RUNNER` (Function App setting): `function` (default; unset = function) runs the
bodies in-process exactly as before. `aca` makes `model_pipeline_timer` /
`model_train_timer` start one job execution and return. The job runs the same body
(`function_app.run_model_pipeline_once` / `run_model_training_once`) under the same blob
leases (`model-pipeline`, `model-train`) and writes the same blobs and status files, so
in-process and job runs can never overlap. A running execution is never doubled. When
the previous execution failed, the timer raises after starting the next one, so the
existing `nfl-gbsv-timer-failures` alert still fires. The train/refit job does this on its
first failure. The model job does it only on two consecutive failures; see "Consecutive
failures" below.

**Platform-failed but completed.** Sometimes the platform marks an execution `Failed`
(`BackoffLimitExceeded` about 60 s after start) even though its container then ran the body
and exited 0. Between 11-26 and 12-02 this happened 4 times, each paging
`nfl-gbsv-timer-failures` for a run that had worked.

- **The completion marker.** When the body returns, the job container writes an immutable
  `batch/executions/<job>/completed/<execution>.json` and updates
  `batch/executions/<job>/last_completed.json`. It holds the execution name (from
  `CONTAINER_APP_JOB_EXECUTION_NAME`, or failing that the replica hostname), the status and the
  revision.
- **Suppression is narrow.** The dispatcher drops the failure only when the marker names exactly
  the execution the platform marked failed, with status `succeeded`, `lock_held` or `skipped`.
  It then logs `BATCH_JOB_PLATFORM_FAILED_BUT_COMPLETED` at WARNING instead of raising. A crash
  or failed body writes no marker and still alerts.
- **Consecutive failures for the model job.** A single failed execution without a marker logs
  `BATCH_JOB_SINGLE_FAILURE` at WARNING and doesn't page. On 12-03 02:45, for example, the
  platform never started the container and the 03:00 tick recovered. The model job pages only
  when the execution before the failed one also failed and has no completion marker, i.e. two
  in a row (`aca_runner.CONSECUTIVE_FAILURES_TO_ALERT`). A broken job fails every tick, so it
  still pages about 30 minutes after it breaks. The weekly train/refit job pages on its first
  failure.
- **No retries.** Replica retries stay at 0: a retry after a crash would find the dead replica's
  lease still held (up to 900 s) and exit 0 with `lock_held`, which would hide the crash.

Identity: the jobs use the existing user-assigned identity `azidw4mvyt43ca5us` (Key Vault
Secrets User, blob access, SQL database user). New grants: `AcrPull` on the registry and
`Container Apps Jobs Operator` on the two jobs (so the Functions can start them). Secrets
are Key Vault references; no values in Bicep, the image, or logs. Job logs go to App
Insights (`cloud_RoleName` `nfl-batch-model` / `nfl-batch-train`) and Log Analytics
(`ContainerAppConsoleLogs_CL`).

## Deploy

`infra/aca/registry.bicep` and `infra/aca/jobs.bicep`, applied by
`scripts/ado/deploy_batch_jobs.sh` in pipeline 12 stage `deploy_batch_jobs` (main only,
after `verify_production`). The image is built from the CI-validated release zip, so its
`release_manifest.json` verifies and boards written by a job carry the same revision as the
Function App.

## Dark test (read-only)

```bash
# start with args overridden to selfcheck / selfcheck-train (copy the job's container, set args)
python -m gbsv_nfl.batch_job selfcheck        # model image checks
python -m gbsv_nfl.batch_job selfcheck-train  # adds training imports; never trains
```

Checks: release VERIFIED, imports, ODBC Driver 18, Key Vault secrets present (booleans),
blob read, a dedicated `aca-selfcheck` lease (never the production locks), a SQL count,
and hydrating the current prediction artifact into a temp dir. Publishes nothing.

## Odds retention (operator-started)

`python -m gbsv_nfl.batch_job odds-retention [--apply]`, started on the train job with a full
template override (copy the job's template, change only command and args), archives and purges odds rows of games whose kickoff is more than 14 days ago. It is
a dry run unless `--apply` is passed. See `docs/runbooks/ODDS_RETENTION.md`.

## Job target resolution (Flex Consumption)

Flex Consumption sets no `WEBSITE_RESOURCE_GROUP`, and its `WEBSITE_OWNER_NAME` is
`+flex-<hash>-webspace` (no subscription). The runner therefore resolves explicit
`NFL_ACA_SUBSCRIPTION_ID` / `NFL_ACA_RESOURCE_GROUP` / `NFL_ACA_<KIND>_JOB`, then valid
platform variables, then the pinned stack (`3a1a4a94-...`, `nfl_gbsv_v1.26_az_rg`). If a
dispatch still cannot run, the timer runs the body in-process under the same lease and
then fails the invocation (`BATCH_DISPATCH_FAILED`) so the timer-failure alert fires.

`GET /api/admin/batch-preflight` (function key) is the read-only check from the Functions
host: the runner value, the resolved job names, and one ARM "list executions" call per job
with the Functions identity. HTTP 200 + `"ok": true` = the timers can start the jobs.

## Cutover (only after the Thu 2026-11-26 KC@BUF game ends, ~11:45 PM ET)

1. Confirm the jobs run the deployed revision:
   `az containerapp job show -g nfl_gbsv_v1.26_az_rg -n azcaj-model-w4mvyt43ca5us --query properties.template.containers[0].image`
   matches `/api/health` `release.source_revision`.
2. `GET /api/admin/batch-preflight` returns 200 and `"ok": true` for both jobs.
3. Flip between :05 and :12 past the hour, after that hour's :00 scoring tick has logged
   `MODEL_RUN_DURATION` and while `locks/model-train.lock` is not leased. An app-setting
   change restarts the Flex instances; flipping mid-run kills that run and its lease then
   blocks the next tick for up to 15 minutes.
   `az functionapp config appsettings set -g nfl_gbsv_v1.26_az_rg -n azfnw4mvyt43ca5us --settings NFL_BATCH_RUNNER=aca`
4. At the next :00/:15/:30/:45 check `BATCH_JOB_STARTED` in App Insights and the execution:
   `az containerapp job execution list -g nfl_gbsv_v1.26_az_rg -n azcaj-model-w4mvyt43ca5us -o table`
   then `MODEL_RUN_DURATION function=model_pipeline_timer status=succeeded` from
   `cloud_RoleName == 'nfl-batch-model'`, board FRESH and `/api/nfl/picks` READY.
5. At :20 check the train job the same way (`model_train_timer`), only once training is
   approved to run on the new compute.

Rollback: `az functionapp config appsettings set ... --settings NFL_BATCH_RUNNER=function`
(or delete the setting). The setting is read on every tick; the platform restarts the app
on any setting change, so no manual restart is needed. In-flight executions finish under their lease; the next timer tick
runs in-process.

## Cost (Central US, consumption)

ACR Basic about $5/month. Jobs bill per second (1 vCPU / 2 GiB model, 2 vCPU / 4 GiB
train) after the monthly free grant: about $10-13/month at today's cadence. Total about
$15-18/month. SQL is not scaled.
