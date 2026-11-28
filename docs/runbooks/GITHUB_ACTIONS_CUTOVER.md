# Cutover: Azure DevOps Pipelines → GitHub Actions

Status (2026-11-28): workflows are committed but **deploys are off**. The Azure DevOps
pipeline `nfl-gbsv-ci` (definition 12, service connection `gbsv-dashboard-wif`) is still
the live deployer. Step 1 (Entra identity) **is applied**. Steps 2–3 are still pending.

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

## 1. Entra identity — APPLIED 2026-11-28

A new NFL-only identity, separate from the shared `ado-gbsv-dashboard-wif`
(`bd5db378-…`). That shared identity holds Contributor + User Access Administrator on
the whole subscription.

| Item | Value |
| --- | --- |
| App registration | `gh-nfl-gbsv-deploy` (object id `e37114f5-837e-43e0-9550-f025397a468c`) |
| Client (app) id → `AZURE_CLIENT_ID` | `be3c95c5-c729-405b-b0f4-ce145b1c164b` |
| Service principal object id | `dd5156bb-232d-433c-8a0d-1fe2cfa8d12e` |
| Client secrets | none (federated credential only) |
| Federated credential `gh-nfl-production` | issuer `https://token.actions.githubusercontent.com`, subject `repo:JDSB123/nfl_gbsv_github_repo:environment:nfl-production`, audience `api://AzureADTokenExchange` |
| Role: Contributor | scope `nfl_gbsv_v1.26_az_rg` (assignment `4dfcb61a-c2af-4644-b789-7cb943d6522a`) |
| Role: Role Based Access Control Administrator, **conditioned** | scope `nfl_gbsv_v1.26_az_rg` (assignment `dfbeb750-61a5-4c06-b79b-ca4a4ae07e54`). It may only assign or remove **Container Apps Jobs Operator** (`b9a307c4-…`) and **AcrPull** (`7f951dda-…`), the two roles `infra/aca/*.bicep` assign. |

The identity has no access outside the NFL resource group. If a future Bicep change assigns
a different role, widen the condition on assignment `dfbeb750-…`. A deploy without that
change fails with `AuthorizationFailed`.

If you add an `infra.yml` what-if/apply workflow, add a federated credential for its
environment (for example `repo:JDSB123/nfl_gbsv_github_repo:environment:nfl-infra`).

To remove everything: delete the app registration `gh-nfl-gbsv-deploy`. That removes the
service principal and the federated credential; then delete the two role assignments above.

## 2. GitHub settings (repo → Settings)

**Environments:** create `nfl-production`. Optionally add required reviewers and restrict
it to the `main` branch. Required reviewers on a private repo need GitHub Team or Enterprise.

**Variables** (Settings → Secrets and variables → Actions → *Variables*). No secrets are needed.

| Name | Value |
| --- | --- |
| `AZURE_CLIENT_ID` | `be3c95c5-c729-405b-b0f4-ce145b1c164b` |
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
