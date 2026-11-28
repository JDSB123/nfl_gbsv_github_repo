# Azure DevOps Status Notice — 2026-09-28 (updated 2026-09-30)

## Local evidence (reproducible)

As of 2026-09-30 the working tree passes the full local gate chain:

- Ruff: all checks passed.
- Strict mypy: no issues found in 109 source files.
- pytest: 289 passed, total coverage 84.14% (floor 80%).
- Secret scan: 0 findings.

Command: run the VS Code task `quality: all local gates`, or:

```bash
uv run ruff check . && uv run mypy && uv run python -m pytest -q && uv run python scripts/secret_scan.py
```

## Hosted verification status (verified 2026-09-30)

Live read-only verification was performed after interactive `az login`.

### Azure resource group `nfl_gbsv_v1.26_az_rg`

All 8 resources present, `provisioningState = Succeeded`:
`azstw4mvyt43ca5us` (storage), `azlogw4mvyt43ca5us` (Log Analytics),
`azplnw4mvyt43ca5us` (Flex plan), `azidw4mvyt43ca5us` (managed identity),
`azkvw4mvyt43ca5us` (Key Vault), `azaiw4mvyt43ca5us` (App Insights),
`azfnw4mvyt43ca5us` (Function App), plus the Failure Anomalies alert rule.

### Function App `azfnw4mvyt43ca5us`

- State: `Running`, HTTPS-only: `true`.
- `GET /api/health` → HTTP 200, `status=alive`, both providers `configured`.
- `GET /api/scope` → HTTP 200, exactly 15 cells / 15 unique segment-market pairs.
- Deployed routes are prefixed `api/` (e.g. `api/health`, `api/scope`,
  `api/nfl/picks`); `predict` and `picks/today` are unprefixed.

### Azure DevOps CI (`nfl-gbsv-ci`, pipeline 12)

- The last 5 runs on `refs/heads/main` FAILED (latest run 3055, 2026-09-28).
- Root cause confirmed from the `Run Ruff` step log (not hosted configuration):
  - `E501` `src/gbsv_nfl/models/baseline.py:901`
  - `E501` `tests/unit/test_models.py:54`
  - `F841` `tests/unit/test_models.py:83`
- The earlier "issue relies entirely on the hosted environment" conclusion was
  incorrect. These are repository lint failures, fixed locally on 2026-09-30 and
  verified green by `uv run ruff check .`. Pushing the fix is expected to turn CI
  green on the next run.
