# SYSTEM ARCHITECTURE

Updated: 2026-08-21 UTC

## Scope invariant

NFL only. Each game is represented by exactly 15 segment-market cells:
- Segments: `1Q`, `1H`, `FG`
- Markets: `spread`, `total`, `moneyline`, `away_team_total`, `home_team_total`

## Runtime components

1. Provider adapters
- The Odds API adapter for event-level market snapshots.
- Virtual Crossing adapter for weather timeline observations.
- Both preserve immutable raw payload references before normalization.

2. Canonical and domain layers
- Canonical game/team/venue identity with deterministic event IDs.
- UTC-aware domain models and explicit unavailable-market provenance.

3. Storage layers
- `data/raw`: immutable source payloads.
- `data/silver/odds_observations.sqlite3`: normalized observations with deterministic duplicate detection.
- `data/pipeline/YYYY-MM-DD`: local pipeline artifacts for reproducible dry runs.

4. Function API surface
- `GET /health`: secret-safe readiness status and provider key presence.
- `GET /scope`: immutable 15-cell NFL scope.
- `GET /predict?game_id=<game_id>`: readiness-gated 15-cell market states, fail-closed when blockers exist.
- `GET /picks/today?season=<season>`: readiness-gated research card. It can emit `LEAN` rows, but official staking remains `PASS`.

5. Cloud infrastructure (Bicep + azd)
- Dedicated resource group: `nfl_gbsv_v1.26_az_rg`.
- Linux Flex Consumption Function App (FC1), storage account, Key Vault, App Insights, Log Analytics, and user-assigned managed identity.
- Key Vault references are used for provider secrets; no secret values in source control.

## Delivery architecture

1. Local validation
- Ruff, strict mypy, pytest, secret scan, package compile checks.

2. Azure DevOps CI/CD
- Entry pipeline: `azure-pipelines.yml`.
- Shared CI template: `.pipelines/templates/ci-steps.yml`.
- Manual-only infrastructure pipeline (not registered): `.pipelines/nfl-gbsv-deploy.yml`.
- Non-production deployment stage uses `scripts/ado/deploy_nonprod.sh` to run:
  - `azd provision --preview --no-prompt`
  - `azd provision --no-prompt`
  - `azd deploy api --no-prompt`
- Post-deploy verification stage uses `scripts/ado/verify_postdeploy.sh` to enforce authenticated `health` and `scope` checks.
- Rollback is protected by an explicit manual `Rollback Gate` stage when deployment or verification fails.

## Security and containment

- Managed identity for storage and Key Vault access.
- Function endpoints require function-level auth.
- No destructive shared-infrastructure actions are performed by default.
- Deployment is constrained to the dedicated environment and resource group.
