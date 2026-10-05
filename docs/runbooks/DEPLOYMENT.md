# DEPLOYMENT RUNBOOK

Updated: 2026-09-09 UTC

## Purpose

Deploy the Azure Functions service safely to the dedicated non-production environment using reproducible `azd` + Bicep commands.

## Preconditions

- Azure service connection exists and can access the target subscription.
- Azure DevOps environment `nfl-gbsv-dev` has required approvals/checks.
- Pipeline variables are configured:
  - `azureServiceConnection`
  - `azdEnvironmentName` (default `nfl-gbsv-v126-dev`)
  - `azureLocation` (default `centralus`)
  - `azureResourceGroup` (default `nfl_gbsv_v1.26_az_rg`)
  - `azureFunctionName` (optional; required when multiple Function Apps exist in the target resource group)
  - `runDeploy` (`true` to enable deploy stage)

## Azure DevOps execution

The only paid production capture is `GET`/`POST` `/fetch/nfl`. Browser dashboards
must read `/api/nfl` and must not ship Function keys. Server-side/internal clients
may read `/api/predictions` with a Function key. Dashboards must not poll `/fetch/nfl`
because that path spends Odds API quota (`HOSTED_CAPTURE_LIMIT=1`).

Read-only hosted surface:

- `GET /api/health` returns `status=alive`, `serving_readiness=not_evaluated`,
  `production_fetch=/fetch/nfl`, and no paid call.
- `GET /api/scope` returns the 15 NFL cells and no paid call.
- `GET /api/predictions` returns the latest board or explicit `UNAVAILABLE` with Function-key auth and no paid call.
- `GET /api/nfl` is the anonymous dashboard-safe latest NFL board alias and no paid call.
- `GET|POST /fetch/nfl` is the paid capture path and returns versioned `nfl-fetch-v2`
  with strict readiness plus a nested `nfl-pick-card-v2`.
- `GET|POST /api/nfl/fetch` is an anonymous, read-only dashboard alias for stored picks. It never
  captures provider data. Authenticated `GET|POST /fetch/nfl` remains the only paid refresh path.

Pipeline file: `azure-pipelines.yml`

1. Start pipeline on `main` or merge a PR to `main`.
   - The pipeline uses `trigger.batch: true`: Azure DevOps may coalesce rapid
     pushes and queue a `batchedCI` run for the newest commit after the active
     run completes. Query runs by exact source SHA before treating a first empty
     list response as a trigger failure.
   - Do not immediately queue a manual duplicate after a push. It can contend
     with the automatic deployment at the Kudu endpoint. Queue a manual run only
     after an incident record establishes that no `batchedCI` run was created
     for the exact source SHA.
2. Confirm `Validate` stage passes.
3. Approve `Deploy Non-Production` environment checks if prompted.
4. Confirm deploy stage completes `azd provision --preview`, `azd provision`, and `azd deploy api`.
5. Confirm `Verify Non-Production Deployment` passes authenticated health, scope, predictions, and `/api/nfl` checks without calling `/fetch/nfl`.
6. If either deployment or verification fails, use the `Rollback Gate` stage to capture a manual rollback decision and operator evidence.

## Local fallback deployment

Run from repository root after Azure authentication:

```bash
azd env select nfl-gbsv-v126-dev
azd provision --preview --no-prompt
azd provision --no-prompt
azd deploy api --no-prompt
azd show
```

## Post-deployment verification

1. Check function app status and indexed functions.
2. Validate authenticated endpoints:
- `GET /api/health` returns HTTP 200, `status=alive`,
  `serving_readiness=not_evaluated`, `production_fetch=/fetch/nfl`.
- `GET /api/scope` returns HTTP 200 and `count=15`.
- `GET /api/predictions` returns HTTP 200, `staking_policy=PASS`, `production_fetch=/fetch/nfl`.
- `GET /api/nfl` returns HTTP 200, `staking_policy=PASS`, `production_fetch=/fetch/nfl`.
- `GET|POST /fetch/nfl` returns HTTP 200 after a successful board refresh. Model gates are
  represented separately: `ready=true, serving_status=READY` or
  `ready=false, serving_status=DEGRADED_RESEARCH_ONLY` with explicit blockers and PASS-only card.
- `GET|POST /api/nfl/fetch` returns the dashboard-safe stored research card without a Function key.
3. Do not call `/fetch/nfl` unless an operator explicitly authorizes a paid capture.
4. Confirm provider settings remain Key Vault references.
5. Confirm no resources outside `nfl_gbsv_v1.26_az_rg` were changed.

## Rollback guidance

- Re-run deployment from a known-good commit using the same pipeline.
- If a code-only regression occurs, run `azd deploy api --no-prompt` from the known-good revision.
- If infrastructure drift is introduced, re-run `azd provision --no-prompt` from the known-good revision and re-verify endpoint behavior.

Use the Azure DevOps `Rollback Gate` stage to ensure rollback is explicit, auditable,
and approved before execution.

## Incident notes

If deployment fails:
1. Capture failed task logs and exact failing command.
2. Record the branch, commit SHA, and pipeline run number.
3. Add a dated audit in `docs/audits/` with root cause and corrective actions.
