# GBSV NFL

Point-in-time-safe foundation for the GBSV NFL betting research, modeling, and
live-decision platform.

## Scope

Exactly:

- 3 segments: 1Q, 1H, Full Game
- 5 markets in each segment: Spread, Total, Money line, Away Team Total, Home Team Total
- 15 segment-market cells per game

## Local setup

1. Use Python 3.12.
2. Run `uv sync --all-groups`.
3. Copy `.env.example` to ignored `.env` and configure keys locally.
4. Run `uv run gbsv-nfl doctor`.
5. Run the validation commands below.

Never paste secrets into prompts or commit `.env`.

## Validation

- `uv run ruff check .`
- `uv run mypy`
- `uv run python -m pytest`
- `uv run python scripts/secret_scan.py`

The Azure DevOps CI definition in [.pipelines/ci.yml](.pipelines/ci.yml) repeats these
gates from the frozen lockfile, compiles the Bicep templates, validates the Azure
Functions package, and publishes test, coverage, infrastructure, and package artifacts.
Pull requests targeting `main` must satisfy its required build-validation policy.

## Azure Functions deployment

The repeatable deployment uses the [deployment manifest](azure.yaml) and subscription-scope
Bicep under [infra](infra). It targets only:

- Subscription: Azure Green Bier Capital
- Region: Central US
- Environment: `nfl-gbsv-v126-dev`
- Resource group: `nfl_gbsv_v1.26_az_rg`
- Hosting: Linux Flex Consumption `FC1`, Python 3.12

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

- Health: `https://azfnw4mvyt43ca5us.azurewebsites.net/api/health`
- Immutable scope: `https://azfnw4mvyt43ca5us.azurewebsites.net/api/scope`

Provider keys are intentionally absent. Health therefore reports both providers
as `not_configured`; actual bookmaker availability remains unknown rather than
fabricated. See [docs/audits/AZURE_DEPLOYMENT_VERIFICATION.md](docs/audits/AZURE_DEPLOYMENT_VERIFICATION.md)
for deployed inventory and verification evidence.

The project currently enforces exactly 15 segment-market states per game,
immutable content-addressed raw payloads, UTC persisted timestamps, direct quotes
only, and explicit unavailability provenance. Current bookmaker availability is
not asserted until authenticated provider responses are captured.

See `START_HERE.md`, `AGENTS.md`, and `docs/ROADMAP.md` for governing constraints
and delivery status.
