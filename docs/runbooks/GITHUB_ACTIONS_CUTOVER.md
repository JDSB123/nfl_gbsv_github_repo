# Cutover: Azure DevOps Pipelines → GitHub Actions

Status (2026-11-28): workflows are committed but **deploys are off**. The Azure DevOps
pipeline `nfl-gbsv-ci` (definition 12, service connection `gbsv-dashboard-wif`) is still
the live deployer. Nothing below has been applied in Azure or GitHub yet.

## What was ported

| Azure DevOps stage (`azure-pipelines.yml`) | GitHub Actions |
| --- | --- |
| `validate` (`.pipelines/templates/ci-steps.yml`) | `.github/workflows/ci.yml` job `validate` (PRs, pushes to main, reusable) |
| `deploy_production` (env `nfl-gbsv-dev`, Exclusive Lock) | `deploy.yml` job `deploy` (env `nfl-production`, concurrency group `nfl-production`) |
| `verify_production` | `deploy.yml` job `verify` (150 min) |
| `deploy_batch_jobs` | `deploy.yml` job `batch` (now inside the same concurrency group) |
| `rollback_gate` (ManualValidation) | `deploy.yml` job `rollback-notice` + manual `workflow_dispatch` with `ref=<known-good SHA>` |

The scripts in `scripts/ado/` are shared by both systems. `deploy_production.sh` gained a
GitHub OIDC `azd auth login` branch; the Azure Pipelines branch is unchanged.
`apply_sql_migrations.sh` emits `::warning::` under GitHub Actions.

## 1. Entra identity (recommended: a new NFL-only app, not `bd5db378`)

The existing `ado-gbsv-dashboard-wif` service principal holds **Contributor + User Access
Administrator on the whole subscription** and is shared by every sport. Give GitHub a
narrower identity:

```bash
SUB=3a1a4a94-45a5-4f7c-8ada-97978221052c
RG=nfl_gbsv_v1.26_az_rg
REPO=JDSB123/nfl_gbsv_github_repo

APP_ID=$(az ad app create --display-name gh-nfl-gbsv-deploy --query appId -o tsv)
az ad sp create --id "$APP_ID"

az ad app federated-credential create --id "$APP_ID" --parameters '{
  "name": "gh-nfl-production",
  "issuer": "https://token.actions.githubusercontent.com",
  "subject": "repo:'"$REPO"':environment:nfl-production",
  "audiences": ["api://AzureADTokenExchange"]
}'

SCOPE=/subscriptions/$SUB/resourceGroups/$RG
az role assignment create --assignee "$APP_ID" --role Contributor --scope "$SCOPE"
# jobs.bicep creates role assignments (Container Apps Jobs Operator for the MI):
az role assignment create --assignee "$APP_ID" \
  --role "Role Based Access Control Administrator" --scope "$SCOPE"
```

Notes:
- `az functionapp keys list` (used by the verify scripts) is covered by Contributor.
- `az acr build` and `az deployment group create` are covered by Contributor on the RG.
- If you later add an `infra.yml` what-if/apply workflow, add a federated credential for its
  environment (for example `repo:$REPO:environment:nfl-infra`).

## 2. GitHub settings (repo → Settings)

**Environments:** create `nfl-production`. Optionally add required reviewers and restrict
it to the `main` branch. Required reviewers on a private repo need GitHub Team or Enterprise.

**Variables** (Settings → Secrets and variables → Actions → *Variables*). No secrets are needed.

| Name | Value |
| --- | --- |
| `AZURE_CLIENT_ID` | the new app's client id |
| `AZURE_TENANT_ID` | `18ee0910-417d-4a81-a3f5-7945bdbd5a78` |
| `AZURE_SUBSCRIPTION_ID` | `3a1a4a94-45a5-4f7c-8ada-97978221052c` |
| `AZURE_RESOURCE_GROUP` | `nfl_gbsv_v1.26_az_rg` |
| `AZURE_FUNCTION_NAME` | `azfnw4mvyt43ca5us` |
| `AZURE_LOCATION` | `centralus` |
| `AZD_ENV_NAME` | `nfl-gbsv-v126-dev` |
| `NFL_DEPLOY_ENABLED` | leave **unset** until step 3 |

**Branch protection / ruleset on `main`:** require the `ci / CI quality and package checks`
status check.

## 3. Switch over (one deployer at a time)

1. Merge the GitHub workflows to `main`; confirm `ci` is green on a PR.
2. In Azure DevOps, disable definition 12 `nfl-gbsv-ci` (and the stale 57/58).
3. Set `NFL_DEPLOY_ENABLED=true`, then run **deploy** manually (`workflow_dispatch`, empty `ref`).
4. Watch `deploy` → `verify` → `batch`. Confirm the ACA jobs run the new image tag.
5. Decide where code is reviewed: GitHub becomes the source of truth, and the AZDO repo is
   archived or kept read-only. Do not push to both.

## 4. Rollback

Run **deploy** manually with `ref` set to the last known-good commit SHA. It re-validates
that commit, redeploys it, and re-verifies it. To return to Azure DevOps instead, unset
`NFL_DEPLOY_ENABLED` and re-enable definition 12.

## Known differences from Azure DevOps

- Test and coverage results show in the job summary and artifact. There are no ADO-style
  Tests or Coverage tabs.
- Artifact retention is 90 days, which limits artifact-based rollback. Rollback by
  re-validating a SHA does not depend on retention.
- `.pipelines/nfl-gbsv-deploy.yml` (unregistered in ADO) is not ported. It cannot succeed
  as written: it uses uv 0.11.24, which the bootstrap script rejects, and it passes azd
  placeholders to plain `az`.
- `azd` is installed by `Azure/setup-azd@v2` (latest). Pin a version once one is verified.
