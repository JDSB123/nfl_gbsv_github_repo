# DEPLOYMENT RUNBOOK

Updated: 2026-08-21 UTC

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

Pipeline file: `azure-pipelines.yml`

1. Start pipeline on `main` or merge a PR to `main`.
2. Confirm `Validate` stage passes.
3. Approve `Deploy Non-Production` environment checks if prompted.
4. Confirm deploy stage completes `azd provision --preview`, `azd provision`, and `azd deploy api`.
5. Confirm `Verify Non-Production Deployment` passes authenticated endpoint checks.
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
- `GET /api/health` returns HTTP 200 and `status=ready`.
- `GET /api/scope` returns HTTP 200 and `count=15`.
3. Confirm provider settings remain Key Vault references.
4. Confirm no resources outside `nfl_gbsv_v1.26_az_rg` were changed.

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
