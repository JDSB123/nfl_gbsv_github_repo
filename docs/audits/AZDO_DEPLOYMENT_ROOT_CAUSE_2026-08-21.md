# AZDO Deployment Root Cause (2026-08-21)

## User-reported issue

Azure DevOps deployment did not work.

## Root cause

The repository had CI validation in `.pipelines/ci.yml`, but no root `azure-pipelines.yml` entrypoint and no Azure DevOps deployment stage.

Practical impact:
- New/default Azure DevOps pipeline creation expects `azure-pipelines.yml` and could not discover a deployment workflow.
- Existing CI workflow validated code but did not provision/deploy the Function App from Azure DevOps.

## Corrective changes

1. Added root pipeline entrypoint `azure-pipelines.yml` with:
- `Validate` stage using locked CI checks.
- `Deploy Non-Production` stage gated to `main` and `runDeploy=true`.
- `Verify Non-Production Deployment` stage with authenticated `health` and `scope` checks.
- `Rollback Gate` manual-approval stage that triggers when deploy or verify fails.

2. Added shared template `.pipelines/templates/ci-steps.yml` and refactored `.pipelines/ci.yml` to reuse it.

3. Added deployment automation script `scripts/ado/deploy_nonprod.sh` that executes:
- `azd provision --preview --no-prompt`
- `azd provision --no-prompt`
- `azd deploy api --no-prompt`

4. Added post-deploy verification script `scripts/ado/verify_postdeploy.sh` that validates:
- authenticated `/api/health` returns `status=ready`.
- authenticated `/api/scope` returns exactly 15 unique segment-market cells.

5. Added architecture and runbook documentation:
- `docs/architecture/SYSTEM_ARCHITECTURE.md`
- `docs/architecture/DATA_FLOW.md`
- `docs/runbooks/DEPLOYMENT.md`

## Evidence status

- Structural gap fixed in source control.
- Full hosted deployment execution still requires an Azure DevOps run with a valid service connection and environment approvals.

## Required operational follow-up

1. Set pipeline variable `azureServiceConnection` to the real service connection name.
2. Ensure Azure DevOps environment `nfl-gbsv-dev` exists with required approvals/checks.
3. Run `azure-pipelines.yml` on `main` and archive run evidence.
