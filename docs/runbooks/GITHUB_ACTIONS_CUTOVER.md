# Cutover: Azure DevOps Pipelines → GitHub Actions

Status (2026-11-28): **cut over.** GitHub Actions is the live deployer.
- The Azure DevOps pipeline `nfl-gbsv-ci` (definition 12) is disabled (`queueStatus=disabled`),
  and the AZDO repo `nfl_gbsv_AZDO` is frozen at `159ecc6`.
- `deploy.yml` runs on every push to `main` and on manual dispatch. It is on by default, and
  `NFL_DEPLOY_ENABLED=false` (a repository variable) turns it off.
- The non-secret deployment coordinates are defaults in `deploy.yml`. A repository variable with
  the same name overrides each one, so no GitHub variables or secrets are required.
- The GitHub environment `nfl-production` is created automatically by the first deploy job. Add
  required reviewers to it if you want a manual approval before each deploy.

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
| Federated credential `gh-nfl-production-immutable` (**the one in use**) | issuer `https://token.actions.githubusercontent.com`, subject `repo:JDSB123@202198339/nfl_gbsv_github_repo@1361765188:environment:nfl-production`, audience `api://AzureADTokenExchange` |
| Federated credential `gh-nfl-production` (legacy format, unused) | same issuer and audience, subject `repo:JDSB123/nfl_gbsv_github_repo:environment:nfl-production` |
| Role: Contributor | scope `nfl_gbsv_v1.26_az_rg` (assignment `4dfcb61a-c2af-4644-b789-7cb943d6522a`) |
| Role: Role Based Access Control Administrator, **conditioned** | scope `nfl_gbsv_v1.26_az_rg` (assignment `dfbeb750-61a5-4c06-b79b-ca4a4ae07e54`). It may only assign or remove **Container Apps Jobs Operator** (`b9a307c4-…`) and **AcrPull** (`7f951dda-…`), the two roles `infra/aca/*.bicep` assign. |

**Subject format.** GitHub issues this repo's OIDC tokens with the immutable subject format
`repo:<owner>@<owner-id>/<repo>@<repo-id>:environment:<env>`. For this repo the owner id is
`202198339` and the repo id is `1361765188`, and a credential that uses only the
`repo:<owner>/<repo>` names fails with AADSTS700213.
- **Rename:** the ids do not change, so the credential keeps working.
- **Transfer to another owner:** the owner (name and id) changes, so add a credential with the
  new subject before or right after the transfer, or `azure/login` fails. The run log of the
  failing login prints the exact subject to use.

When you add an environment, create its credential in this same format.

The identity has no access outside the NFL resource group. If a future Bicep change assigns
a different role, widen the condition on assignment `dfbeb750-…`. A deploy without that
change fails with `AuthorizationFailed`.

If you add an `infra.yml` what-if/apply workflow, add a federated credential for its
environment, for example
`repo:JDSB123@202198339/nfl_gbsv_github_repo@1361765188:environment:nfl-infra`.

To remove everything: delete the app registration `gh-nfl-gbsv-deploy`. That removes the
service principal and the federated credential; then delete the two role assignments above.

## 2. GitHub settings (optional)

Nothing is required. Optional additions:
- **Approvals:** required reviewers on the `nfl-production` environment. Required reviewers on a
  private repo need GitHub Team or Enterprise.
- **Branch protection:** a ruleset on `main` requiring the `ci / CI quality and package checks`
  status check.
- **Overrides:** repository variables `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and
  `AZURE_SUBSCRIPTION_ID` override the `deploy.yml` defaults. The resource group, Function App,
  location and azd env are fixed in `deploy.yml`, because the deploy scripts hard-guard them.
- **Branch policy:** restrict the `nfl-production` environment to the `main` branch. `deploy.yml`
  already refuses any revision that is not on `main`.

## 3. Cutover (done 2026-11-28)

1. Both workflows merged to `main`; `ci` is green.
2. ADO definitions disabled (`queueStatus=disabled`):
   - 12 `nfl-gbsv-ci`, the old deployer
   - 57 and 58, the 2026-11-01 one-offs that still had push triggers

   39 `nfl-stats-research` (manual, no production service connection) stays enabled.
3. `deploy.yml` made default-on (PR #3). Its merge to `main` triggered the first GitHub deploy,
   recorded below.
4. First GitHub deploy: **succeeded** 2026-11-28, run
   https://github.com/JDSB123/nfl_gbsv_github_repo/actions/runs/46187357096 (`main` @ `9c4ef39`).
   - Attempt 1 failed at `azure/login` and never reached Azure (AADSTS700213). See the
     federated-credential note in section 1.
   - Attempt 2, after the credential fix, passed every stage: guard, ci, deploy
     (`azd deploy`, 20:50Z), verify (SQL migrations, board rebuild, endpoint verification) and
     batch (ACR build plus the ACA job roll).
   - Azure confirms both `azcaj-model` and `azcaj-train` run `nfl-batch:9c4ef39…`, last modified
     by `be3c95c5` (`gh-nfl-gbsv-deploy`).

## 4. Rollback

Run **deploy** manually from `main` with `ref` set to the last known-good commit SHA. The
commit must be on `main`, or the `guard` job refuses it. The run re-validates the commit,
redeploys it, and re-verifies it.

Do not merge to `main` until the rollback run has started its deploy job. GitHub keeps only one
pending run per concurrency group, so a newer push would replace a rollback that is still
waiting. To return to Azure DevOps instead:
1. Set `NFL_DEPLOY_ENABLED=false`. This only stops *new* runs: a release that already passed
   the `ci` job keeps going.
2. Drain GitHub: wait for (or cancel) every queued and in-progress **deploy** run, and confirm
   in the resource group's deployment history and ACR task runs that none of its `azd deploy`,
   `az deployment group create` or `az acr build` operations is still running.
3. Only then set definition 12 back to `queueStatus=enabled`.
4. Queue it on AZDO `main` (`159ecc6`). Note that AZDO does not contain the GitHub-only changes.

## Known differences from Azure DevOps

- Test and coverage results show in the job summary and artifact. There are no ADO-style
  Tests or Coverage tabs.
- Artifact retention is 90 days, which limits artifact-based rollback. Rollback by
  re-validating a SHA does not depend on retention.
- `.pipelines/nfl-gbsv-deploy.yml` (unregistered in ADO) is not ported. It cannot succeed
  as written: it uses uv 0.11.24, which the bootstrap script rejects, and it passes azd
  placeholders to plain `az`.
- `azd` is installed by `Azure/setup-azd@v2` (latest). Pin a version once one is verified.
