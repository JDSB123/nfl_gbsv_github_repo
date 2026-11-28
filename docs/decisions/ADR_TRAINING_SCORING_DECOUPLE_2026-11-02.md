# ADR: Decouple training from the 15-minute scoring timer (2026-11-02)

## Incident (all times CST, 2026-11-02, MNF CHI @ SEA kickoff 7:15 PM)
- 5:16 PM: PR 1146 merged (`models/stats_ensemble.py`, board-time QB depth fix) and deployed.
- 5:48 PM: kickoff window predict-only run logged
  `model cache: rejecting blob artifact: model code fingerprint mismatch (new deployment)`
  -> `Bootstrapping with full training run` -> `TRAIN_CHECKPOINT_NEW ... reason=different model code/policy`.
- 5:45 PM tick ran 2,617 s and deferred at 40 min (`PIPELINE_TRAIN_DEFERRED ... rows_checkpointed=118 elapsed_s=2427`).
- 6:30 PM tick resumed (attempt 2), dataset build 1,187 s, train done 7:03 PM, 2,084 s total.
- The singleton timer skipped the 6:00, 6:15, 6:45 and 7:00 PM ticks; normal ticks are 18-157 s.

## Root cause
`model_code_fingerprint()` hashed every file under `models/` and `features/`. `stats_ensemble.py`
only runs in `pipeline/board.py` (the board-time stats overlay) and never affects the trained
artifact, but editing it invalidated the artifact. Predict-only windows then trained inline on
the scoring timer (`run_model_pipeline` bootstrap), which takes 35-45 min on Flex (2 GB).
A completed train checkpoint was also never reused ("previous run completed" -> rebuild every
current-season row, ~20 min).

## Decision
1. Fingerprint = static import closure of the training entry points (`models/baseline.py`,
   `models/bakeoff.py`, `models/quality.py`, `models/feature_policy.py`) inside `models/` and
   `features/`, plus `pipeline/model_pipeline.py` and `pipeline/model_artifacts.py`.
   Board-time models (`stats_*`, `qb_identity`, ...) no longer force a retrain.
2. `GBSV_NFL_DECOUPLED_TRAINING` (default on):
   - `model_pipeline_timer` (every 15 min) only scores. A rejected artifact (fingerprint or age)
     is served stale (`MODEL_ARTIFACT_STALE_SERVED`, max 14 days, never across policy/season/train
     window) and a `train` request is queued (`TRAIN_REQUEST_QUEUED_STALE_ARTIFACT`). Inline
     bootstrap only happens when no artifact exists at all. It claims only `predict` requests.
   - New `model_train_timer` (hourly at :20, lease `model-train`) runs the daily window
     (03:20 UTC falls in the 02:30-03:30 window) and `train` requests, with deferral/resume.
   - `false` restores the previous coupled behaviour without a redeploy.
3. Checkpoint reuse (`predictions-cache/v2/season-<s>/train-checkpoint/state.json`):
   - Completion stores `input_signature` (checkpoint key + all final scores) and `final_game_ids`.
   - Non-forced, non-resume train requests and daily windows are skipped
     (`TRAIN_SKIPPED_INPUTS_UNCHANGED`) when the signature matches and a current-code artifact is
     < 24 h old.
   - A new train with the same key seeds rows of games that were final in the completed run
     (<= 7 days old), so only new games are rebuilt. Row contents and frame order are unchanged.
4. Telemetry: `MODEL_RUN_DURATION` trace + `gbsv_nfl.model_run.duration` OTel histogram for both
   timers; `MODEL_RUN_SLOW` above 600 s (scoring) / 3,300 s (train). Alert
   `nfl-gbsv-model-run-slow` in `infra/log_alerts.bicep`.
5. OpenCensus (`opencensus-ext-azure`, retired; SyntaxWarning on every cold start) replaced by
   `azure-monitor-opentelemetry` (`configure_azure_monitor`, AAD via
   `APPLICATIONINSIGHTS_AUTHENTICATION_STRING`, logs only through `gbsv_nfl.otel` to avoid
   duplicating host-shipped worker logs).

Model math and the `predictions/latest.json` / `board.json` contracts are unchanged.

## Host "unhealthy" while checks look healthy
The full message shows the third entry is the failing one:
`"azure.functions.webjobs.storage":{"status":"Unhealthy","description":"Unable to create client for AzureWebJobsStorage"}`.
The app's identity-based storage works (all blob reads/writes, leases and timers run), and the
settings match the documented Flex pattern (`AzureWebJobsStorage__accountName`, `__credential=
managedidentity`, `__clientId`, no empty `AzureWebJobsStorage`). This matches open host bugs
Azure/azure-functions-host#11636 / #11782 (WebJobsStorageHealthCheck with identity-based storage
on Flex); the fix is host-side. It is a benign warning (~30-75/day since 2026-10-20). Not fixed in
app code; do not switch to a key-based connection string. Re-check after the host update; if it
persists, filter `EventName == "Unhealthy"` from the trace sampling or open a support case.

## Rollout
- Merge -> CI -> `deploy_production` (code only, `AZD_SKIP_PROVISION=true`).
- First deploy changes the fingerprint (model_pipeline.py/model_artifacts.py edited): scoring keeps
  serving the 2026-11-03 00:30Z artifact (stale-flagged) and queues one train; `model_train_timer`
  trains at the next :20 (may defer once and resume the following hour).
- Expect `model_pipeline_timer` 20-160 s; `model_train_timer` up to ~45 min.
- Alert rule is not auto-applied: `az deployment group create -g nfl_gbsv_v1.26_az_rg -f infra/log_alerts.bicep`.
- Rollback: set `GBSV_NFL_DECOUPLED_TRAINING=false` or redeploy the previous package.
