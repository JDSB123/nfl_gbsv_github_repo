# ADR: Deploy the NFL stack from GitHub Actions instead of Azure DevOps

- Status: Accepted (owner-directed), 2026-11-28
- Scope: `nfl_gbsv_v1.26_az_rg` (Function App `azfnw4mvyt43ca5us`, ACA batch jobs, SQL migrations)

## Context

The NFL code lived in Azure DevOps (`gbsv-dashboard/nfl_gbsv_AZDO`) and deployed through
pipeline 12 `nfl-gbsv-ci`. That pipeline used the shared service connection
`gbsv-dashboard-wif` (app `bd5db378-…`). Across the subscription, that connection holds
Contributor and User Access Administrator, and it is shared by every sport. The owner directed
that development and deployment move to GitHub (`JDSB123/nfl_gbsv_github_repo`), using GitHub
Actions.

## Decision

1. **History:** GitHub holds the full imported history (AZDO `main` @ `159ecc6`). The AZDO repo
   is frozen.
2. **CI:** `.github/workflows/ci.yml` runs the same gates as `.pipelines/templates/ci-steps.yml`.
3. **Deploys:** `.github/workflows/deploy.yml` runs deploy → verify → batch on pushes to `main`
   and on manual dispatch.
   - It signs in to Azure with Entra OIDC as a new NFL-only app, `gh-nfl-gbsv-deploy`. The app
     has no secret, and its federated subject is the `nfl-production` environment.
   - The app has Contributor on the resource group, plus Role Based Access Control
     Administrator conditioned to the two roles the Bicep assigns (Container Apps Jobs
     Operator and AcrPull).
4. **Retire AZDO:** ADO definitions 12, 57 and 58 are disabled, so the two systems never both
   deploy.
5. **Guardrails:**
   - only commits already on `main` deploy
   - one release at a time (workflow concurrency group)
   - provisioning stays off (`AZD_SKIP_PROVISION=true`)
   - the scripts refuse any other resource group
   - kill switch: repository variable `NFL_DEPLOY_ENABLED=false`

## Alternatives considered

- **Keep AZDO as the deployer and mirror the code to GitHub.** Rejected: it leaves two sources
  of truth, and the owner asked for GitHub.
- **Add GitHub federated credentials to the shared `bd5db378` app.** Rejected: it would give
  GitHub that app's subscription-wide Contributor and User Access Administrator, and its reach
  into other sports.
- **Store a client secret in GitHub.** Rejected: OIDC needs no stored secret.

## Consequences

- **Testing:** the first GitHub deploy is the integration test of the new identity's
  permissions. A missing permission fails the run before or during `azd deploy`, and the
  rollback path is in `docs/runbooks/GITHUB_ACTIONS_CUTOVER.md`.
- **Lost ADO features:** the Tests and Coverage tabs and the ManualValidation gate. These are
  replaced by the job summary, artifacts and optional environment reviewers.
- **Rollback:** redeploy a known-good SHA that is on `main`, or follow the documented drain then
  re-enable procedure for ADO.
