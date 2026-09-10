# Production Surface and Local Workflow Repair - 2026-09-10

## Scope

Repaired Linux dev-container local workflow paths and aligned the hosted HTTP surface with the production fetch contract.

## Changes

- VS Code local tasks now use Linux paths for `.venv/bin`, repo-local Functions Core Tools, and Azurite.
- `scripts/bootstrap_local.ps1` selects platform-appropriate tool shims and repairs stale local tool installs with `npm ci` when probes fail.
- `scripts/stop_local.ps1` supports Linux `/proc` port ownership checks while preserving the repository-scoped process guard.
- CLI now exposes `pipeline board` and `pipeline live-dry-run` commands backed by existing tested pipeline modules.
- Hosted read-only surface now includes `/api/health`, `/api/scope`, and `/api/predictions`.
- Hosted paid capture is isolated to `GET`/`POST` `/fetch/nfl`; verification does not call this route.

## Proof

Commands run locally:

```text
pwsh -NoProfile -File /workspace/scripts/bootstrap_local.ps1
pwsh -NoProfile -File /workspace/scripts/stop_local.ps1
uv run python -m pytest tests/unit/test_function_app.py tests/unit/test_cli.py tests/unit/test_verify_postdeploy.py -q --no-cov
uv run ruff check .
uv run mypy
uv run python -m pytest
uv run python scripts/secret_scan.py
uv run gbsv-nfl pipeline board --season 2026 --capture-limit 0
uv run gbsv-nfl pipeline live-dry-run --season 2026 --capture-limit 0
uv run gbsv-nfl reports readiness --no-fail-on-blockers
uv run gbsv-nfl reports picks-today --season 2026 --lookahead-hours 24
```

Observed results:

- Bootstrap and stop tasks passed in the Debian dev container.
- Focused route/CLI/verifier tests: 39 passed.
- Full local gates: Ruff passed, mypy passed, 192 tests passed, coverage 82.91%.
- Secret scan: `secret_scan_findings=0`.
- No-paid local board: 32 games, 480 cells, 32 quoted-cell games, 5 full-15 union games, 6 full-15 bookmaker/game groups.
- Local readiness after no-paid run: `ready=false` only because latest stored observation was stale for the 8-hour serving window.
- 24-hour research card: staking policy `PASS`, official bet count `0`, tracking lean count `0`.

## Production Activation

Commands run after pushing to Azure DevOps:

```text
AZD_ENV_NAME=nfl-gbsv-v126-dev AZURE_LOCATION=centralus AZURE_RESOURCE_GROUP=nfl_gbsv_v1.26_az_rg AZD_PREVIEW=false AZD_SKIP_PROVISION=true bash scripts/ado/deploy_nonprod.sh
AZURE_RESOURCE_GROUP=nfl_gbsv_v1.26_az_rg AZURE_FUNCTION_NAME=azfnw4mvyt43ca5us bash scripts/ado/verify_postdeploy.sh
POST https://azfnw4mvyt43ca5us.azurewebsites.net/fetch/nfl?season=2026&capture_limit=1
GET https://azfnw4mvyt43ca5us.azurewebsites.net/api/predictions
```

Observed results:

- Code-only `azd deploy api` succeeded in 1 minute 36 seconds.
- Read-only post-deploy verification passed without calling `/fetch/nfl`.
- One operator-authorized production `/fetch/nfl` call returned HTTP 200.
- Production capture inserted 198 new observations and reported 4 duplicates for SF at LAR.
- Production board run `20260910T195737Z` produced 32 games and 480 cells.
- Hosted `/api/predictions` returned `status=AVAILABLE`, `staking_policy=PASS`, `production_fetch=/fetch/nfl`.
- Hosted prediction coverage after capture: 198 observations, 11 books, 1 full-15 bookmaker/game group, max quoted cells by book 15, max quoted cells union 15.

Azure CLI remained unauthenticated, but Azure Developer CLI (`azd`) authentication was available and was used for deployment and transient function-key retrieval. No secret values were printed or committed.