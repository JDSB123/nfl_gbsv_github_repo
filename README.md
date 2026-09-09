# GBSV NFL

Point-in-time-safe foundation for the GBSV NFL betting research, modeling, and
live-decision platform.

## Scope

Exactly:

- 3 segments: 1Q, 1H, Full Game
- 5 markets in each segment: Spread, Total, Money line, Away Team Total, Home Team Total
- 15 segment-market cells per game

## Local setup

1. Use Python 3.14.
2. Run `pwsh -NoProfile -File scripts/bootstrap_local.ps1`. This restores the frozen
   Python environment and the exact repository-local Functions Core Tools version.
3. Copy `.env.example` to ignored `.env` and configure keys locally.
4. Run `uv run gbsv-nfl doctor`.
5. Run the validation commands below.

Never paste secrets into prompts or commit `.env`.

## Schedule ingestion

Run `uv run gbsv-nfl ingest schedule --season 2026` to ingest the public nflverse
schedule. The command resolves the latest schedule commit first, downloads through an
immutable commit URL, stores exact compressed source bytes and commit metadata under the
ignored data directory, verifies the exact schema, and converts the documented Eastern
kickoff time to UTC.

The schedule artifact's aggregate odds columns are deliberately excluded from direct
bookmaker quote models. Venue coordinates and venue-local timezones are also not supplied
by this source and remain an explicit enrichment gap. See the
[schedule data contract](docs/data_contracts/NFLVERSE_SCHEDULE_INGESTION.md) and
[verification audit](docs/audits/NFLVERSE_SCHEDULE_INGESTION_AUDIT.md).

## Validation

- `uv run ruff check .`
- `uv run mypy`
- `uv run python -m pytest`
- `uv run python scripts/secret_scan.py`

The root Azure DevOps pipeline in [azure-pipelines.yml](azure-pipelines.yml) now
provides both CI and non-production CD stages. CI reuses
[.pipelines/templates/ci-steps.yml](.pipelines/templates/ci-steps.yml), while
[.pipelines/ci.yml](.pipelines/ci.yml) remains available for CI-only branch-policy
validation.

The pipeline runs locked quality gates, compiles Bicep, validates and archives the
Functions package, and publishes test/coverage/infra artifacts. On `main`, the
deployment stage runs the reviewed `azd` path through
[scripts/ado/deploy_nonprod.sh](scripts/ado/deploy_nonprod.sh), with deployment
guarded by:

- an Azure service connection in variable `azureServiceConnection`;
- environment approvals/checks on Azure DevOps environment `nfl-gbsv-dev`;
- branch condition `refs/heads/main` and variable gate `runDeploy=true`.

After deployment, the pipeline runs authenticated endpoint verification through
[scripts/ado/verify_postdeploy.sh](scripts/ado/verify_postdeploy.sh). If deployment
or verification fails, `Rollback Gate` is raised as a manual approval stage before
any rollback action.

## VS Code workflow and boundaries

- **Local:** use **Run and Debug > Attach to Python Functions** or press F5. The
  pre-launch task restores locked tools and starts the host on port 7072. VS Code is
  pinned to `.venv` and `.tools/functions-core-tools`; it does not use the globally
  installed preview Functions Core Tools. The ignored `.azurite` directory provides
  repository-local development storage and is started before the Functions host. The
  post-debug task stops only processes whose ancestry is scoped to this repository.
- **Azure DevOps:** use pull requests into protected `main`. `azure-pipelines.yml`
  is the authoritative CI/CD entrypoint; `.pipelines/ci.yml` is a CI-only
  companion for strict validation workflows.
- **Azure:** use only the reviewed `azd`/Bicep commands below, with the selected
  `nfl-gbsv-v126-dev` environment targeting `nfl_gbsv_v1.26_az_rg`. Do not use the
  Azure Functions extension's direct Publish command for infrastructure changes.

The ignored `local.settings.json`, `.env`, `.azure`, `.venv`, and installed `.tools`
payload remain machine-local. Only tool manifests and VS Code workflow metadata are
tracked.

## Azure Functions deployment

The repeatable deployment uses the [deployment manifest](azure.yaml) and subscription-scope
Bicep under [infra](infra). It targets only:

- Subscription: Azure Green Bier Capital
- Region: Central US
- Environment: `nfl-gbsv-v126-dev`
- Resource group: `nfl_gbsv_v1.26_az_rg`
- Hosting: Linux Flex Consumption `FC1`, Python 3.14

After Azure authentication, select the existing environment and use the
validated two-phase workflow:

1. `azd env select nfl-gbsv-v126-dev`
2. `azd provision --preview --no-prompt`
3. `azd provision --no-prompt`
4. `azd deploy api --no-prompt`
5. `azd show`

Both production endpoints require a Function host or function key. Retrieve a
key directly into a local shell variable with Azure CLI and send it in the
`x-functions-key` header; never print, persist, or commit the key.

- Health: `https://azfnw4mvyt43ca5us.azurewebsites.net/health`
- Immutable scope: `https://azfnw4mvyt43ca5us.azurewebsites.net/scope`
- Fail-closed prediction state: `https://azfnw4mvyt43ca5us.azurewebsites.net/predict?game_id=<game_id>`
- Research pick card: `https://azfnw4mvyt43ca5us.azurewebsites.net/picks/today?season=2026&lookahead_hours=24`

Provider settings are configured in Azure via Key Vault references (no secret
values in source control). Authenticated health reports both providers as
`configured`; bookmaker-level availability and full 15-cell completeness must
still be proven from captured responses and coverage artifacts. See
[docs/audits/AZURE_DEPLOYMENT_VERIFICATION.md](docs/audits/AZURE_DEPLOYMENT_VERIFICATION.md)
for deployed inventory and verification evidence.

The project currently enforces exactly 15 segment-market states per game,
immutable content-addressed raw payloads, UTC persisted timestamps, direct quotes
only, and explicit unavailability provenance. Current bookmaker availability is
not asserted until authenticated provider responses are captured.

The pick-card endpoint may emit research `LEAN` rows, but official staking remains
`PASS` and `official_bet_count` must be `0` until a separate operator-approved
betting policy is enabled.

See `START_HERE.md`, `AGENTS.md`, and `docs/ROADMAP.md` for governing constraints
and delivery status.
