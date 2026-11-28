# VS Code Local / Azure DevOps / Azure Boundary Verification

Verified: 2026-08-15 UTC

## Result

The reviewed VS Code setup is operational and keeps three explicit boundaries:

1. **Local execution** uses workspace Python `.venv`, frozen `uv.lock`, Azure
   Functions Core Tools 4.11.0, and Azurite 3.36.0 under ignored `.tools` and
   `.azurite` paths. It does not resolve the globally installed Functions Core Tools
   4.12.0 preview.
2. **Azure DevOps validation** uses repository `nfl_gbsv_AZDO`, pipeline 12
   (`nfl-gbsv-ci`), `.pipelines/ci.yml`, and blocking build policy 10 on
   `refs/heads/main`. Read-only verification found latest run 1575 succeeded.
3. **Azure deployment** remains the existing `azd`/Bicep path. The selected
   environment is `nfl-gbsv-v126-dev`, scoped to subscription
   `3a1a4a94-45a5-4f7c-8ada-97978221052c`, region `centralus`, and resource group
   `nfl_gbsv_v1.26_az_rg`. The VS Code direct Publish command is not the
   infrastructure workflow.

## Local executable evidence

- Bootstrap restored frozen Python dependencies and exact local tools.
- The actual VS Code `func: host start` dependency chain started local Azurite,
  Functions Host v4 on port 7072, and Python debugging on port 9091.
- Both HTTP functions indexed without startup errors.
- `health` returned `ready`.
- `scope` returned exactly 15 cells and 15 unique segment-market pairs.
- Ruff passed, strict mypy passed, 31 tests passed, coverage was 95.58%, and the
  repository secret scan returned zero findings.
- The scoped cleanup task closed ports 7072, 9091, 10000, 10001, and 10002.
- No Docker resource was read, changed, stopped, or deleted.

## Deployed resource inventory

Read-only Azure Resource Graph verification considered all accessible subscriptions
and returned these eight resources in the exact resource group:

| Resource | Type | Location | State |
| --- | --- | --- | --- |
| `Failure Anomalies - azaiw4mvyt43ca5us` | Smart detector alert rule | global | Enabled |
| `azaiw4mvyt43ca5us` | Application Insights | centralus | Succeeded |
| `azkvw4mvyt43ca5us` | Key Vault | centralus | Succeeded |
| `azidw4mvyt43ca5us` | User-assigned managed identity | centralus | Present |
| `azlogw4mvyt43ca5us` | Log Analytics workspace | centralus | Succeeded |
| `azstw4mvyt43ca5us` | Storage account | centralus | Succeeded |
| `azplnw4mvyt43ca5us` | Flex Consumption server farm | centralus | Succeeded |
| `azfnw4mvyt43ca5us` | Function App | centralus | Running; user-assigned identity |

## Containment notes

- `.env`, `local.settings.json`, `.azure`, `.venv`, installed npm payloads, and
  Azurite data remain ignored and machine-local.
- Only the exact local npm manifests are tracked, making tool restoration
  reproducible without committing binaries or emulator state.
- Normal Azurite startup output is used only for background readiness and does not
  create entries in the VS Code Problems view.
- The npm audit for the latest compatible local tool tree currently reports 3 high
  and 8 moderate transitive findings. npm's offered fixes require unsupported
  downgrades of Functions Core Tools or Azurite. These tools are therefore confined
  to loopback-only local development, never shipped in the Function package, and
  remain an explicit update-review item.

## Reproduction

- Bootstrap: `pwsh -NoProfile -File scripts/bootstrap_local.ps1`
- F5: select `Attach to Python Functions`.
- Cleanup: `pwsh -NoProfile -File scripts/stop_local.ps1`
- Full local gates: run the VS Code task `quality: all local gates`.

Machine-readable evidence is stored beside this report in
`docs/audits/vscode_environment_verification.json`.