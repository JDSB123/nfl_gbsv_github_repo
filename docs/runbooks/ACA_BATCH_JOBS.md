# NFL batch compute on Container Apps Jobs

Owner-approved 2026-11-25 7:43 PM ET ("Move training and model runs to Container Apps").

## What runs where

| Piece | Where | Notes |
| --- | --- | --- |
| Timers, HTTP API, odds capture, post-game | Function App `azfnw4mvyt43ca5us` | unchanged |
| Model runs (15-min scoring tick) | `azcaj-model-w4mvyt43ca5us` (1 vCPU / 2 GiB, 1 h timeout) | when `NFL_BATCH_RUNNER=aca` |
| Training (hourly :20 tick) | `azcaj-train-w4mvyt43ca5us` (2 vCPU / 4 GiB, 3 h timeout) | when `NFL_BATCH_RUNNER=aca` |
| Image | `azcrw4mvyt43ca5us.azurecr.io/nfl-batch:<commit sha>` (ACR Basic) | built by pipeline 12 |
| Environment | `azcaew4mvyt43ca5us` (Consumption, logs to `azlogw4mvyt43ca5us`) | |

`NFL_BATCH_RUNNER` (Function App setting): `function` (default; unset = function) runs the
bodies in-process exactly as before. `aca` makes `model_pipeline_timer` /
`model_train_timer` start one job execution and return. The job runs the same body
(`function_app.run_model_pipeline_once` / `run_model_training_once`) under the same blob
leases (`model-pipeline`, `model-train`) and writes the same blobs and status files, so
in-process and job runs can never overlap. A running execution is never doubled. When
the previous execution failed, the timer raises after starting the next one, so the
existing `nfl-gbsv-timer-failures` alert still fires.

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

## Cutover (only after the Thu 2026-11-26 KC@BUF game ends, ~11:45 PM ET)

1. Confirm the jobs run the deployed revision:
   `az containerapp job show -g nfl_gbsv_v1.26_az_rg -n azcaj-model-w4mvyt43ca5us --query properties.template.containers[0].image`
   matches `/api/health` `release.source_revision`.
2. `az functionapp config appsettings set -g nfl_gbsv_v1.26_az_rg -n azfnw4mvyt43ca5us --settings NFL_BATCH_RUNNER=aca`
3. At the next :00/:15/:30/:45 check `BATCH_JOB_STARTED` in App Insights and the execution:
   `az containerapp job execution list -g nfl_gbsv_v1.26_az_rg -n azcaj-model-w4mvyt43ca5us -o table`
   then `MODEL_RUN_DURATION function=model_pipeline_timer status=succeeded` from
   `cloud_RoleName == 'nfl-batch-model'`, board FRESH and `/api/nfl/picks` READY.
4. At :20 check the train job the same way (`model_train_timer`), only once training is
   approved to run on the new compute.

Rollback: `az functionapp config appsettings set ... --settings NFL_BATCH_RUNNER=function`
(or delete the setting). In-flight executions finish under their lease; the next timer tick
runs in-process.

## Cost (Central US, consumption)

ACR Basic about $5/month. Jobs bill per second (1 vCPU / 2 GiB model, 2 vCPU / 4 GiB
train) after the monthly free grant: about $10-13/month at today's cadence. Total about
$15-18/month. SQL is not scaled.
