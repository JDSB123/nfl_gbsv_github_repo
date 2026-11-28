# Cloud Data Activation - 2026-09-09

## Scope

Activated the deployed NFL Function App to read validated readiness data from Azure Blob-backed storage without fabricating data or invoking paid capture endpoints.

## Changes

- Added `/data/upload` as a function-key-protected, approved-path data artifact upload route.
- Added `/predict` hydration from `GBSV_NFL_BLOB_CONTAINER` before readiness evaluation.
- Seeded only validated local artifacts into `gbsv-nfl-data`:
  - `silver/odds_observations.sqlite3`
  - `pipeline/2026-09-09/features.json`
  - `pipeline/2026-09-09/model_quality.json`
  - `pipeline/2026-09-09/predictions.json`
- Reset infrastructure default for `GBSV_NFL_ENABLE_DATA_UPLOAD` to `false` after seeding. Future upload windows require an explicit operator setting change.

## Proof

- Local gates before seeding: Ruff pass, type check pass, test suite `176 passed`, secret scan `0 findings`.
- Direct storage data-plane upload from the container identity failed with HTTP 403, so seeding used the Function's managed identity through the guarded route.
- Seeded artifact upload results:
  - `silver/odds_observations.sqlite3`: `16601088` bytes, HTTP 200
  - `pipeline/2026-09-09/features.json`: `622469` bytes, HTTP 200
  - `pipeline/2026-09-09/model_quality.json`: `90` bytes, HTTP 200
  - `pipeline/2026-09-09/predictions.json`: `231651` bytes, HTTP 200
- Deployed `/predict?game_id=postdeploy-smoke` after seeding returned HTTP 200 with `ready=true`, `blockers=[]`, `freshness_games=263`, and `prediction_count=541`.
- Deployed `/predict?game_id=nfl-15d72e8f-ce2e-5ed8-8f0f-8a15f4d6adc2` returned HTTP 200 with `ready=true`, 15 market states, and 15 available states.

## Reproducible Commands

```bash
uv run ruff check .
uv run mypy
uv run python -m pytest
uv run python scripts/secret_scan.py
AZD_ENV_NAME=nfl-gbsv-v126-dev AZURE_LOCATION=centralus AZURE_RESOURCE_GROUP=nfl_gbsv_v1.26_az_rg AZD_PREVIEW=false AZD_SKIP_PROVISION=false bash scripts/ado/deploy_nonprod.sh
AZURE_SUBSCRIPTION_ID=3a1a4a94-45a5-4f7c-8ada-97978221052c AZURE_RESOURCE_GROUP=nfl_gbsv_v1.26_az_rg AZURE_FUNCTION_NAME=azfnw4mvyt43ca5us bash scripts/ado/verify_postdeploy.sh
```