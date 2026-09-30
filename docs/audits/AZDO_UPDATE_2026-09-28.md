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

## Hosted verification status

Live Azure / Azure DevOps verification is currently BLOCKED, not confirmed.

- The cached Azure CLI token is expired/revoked (`AADSTS50173`); management-plane
  reads against subscription `3a1a4a94-45a5-4f7c-8ada-97978221052c` fail until an
  interactive `az login --tenant 18ee0910-417d-4a81-a3f5-7945bdbd5a78` is
  performed by the account owner.
- No read-only inventory of resource group `nfl_gbsv_v1.26_az_rg` or the Function
  App could be captured in this session.

Per the evidence-over-claims rule, no assertion that the hosted deployment is
healthy — or that any remaining failure lies solely in hosted configuration —
should be treated as verified until the following are captured with real output:

1. `az resource list -g nfl_gbsv_v1.26_az_rg -o table`
2. `az functionapp show -g nfl_gbsv_v1.26_az_rg -n <app> --query state`
3. Latest Azure Pipelines run result for `nfl-gbsv-ci` (pipeline 12).
4. Authenticated `GET /health` and `GET /scope` against the deployed Function App.

Until then, treat the hosted deployment state as UNVERIFIED.
