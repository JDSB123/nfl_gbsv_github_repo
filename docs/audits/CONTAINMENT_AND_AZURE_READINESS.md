# Containment and Azure Readiness Audit

Audit timestamp: 2026-08-14 UTC

## Local containment

- Workspace root: `C:\Users\JB\dev_local_jb\nfl_gbsv_local`.
- Project Python executable and prefix are inside `.venv` under the workspace.
- `uv.lock` pins the reproducible dependency solution; project commands use `uv run`.
- `.env`, `.venv`, caches, coverage output, logs, generated outputs, and `data/*` except `data/.gitkeep` are ignored.
- `.vscode/settings.json` is now versioned for repeatability.
- Unrelated absolute Sentinel extension paths were removed from workspace settings.
- Workspace settings select the local `.venv`, load the local environment in Python terminals, start terminals at the workspace root, and place the panel on the right.
- No global package installation or global VS Code setting mutation was performed.
- The base Python 3.12 installation is outside the workspace, as expected; the active environment and installed project dependencies are inside `.venv`.

## Quality state

Final containment validation:

- Ruff: passed.
- strict mypy: passed.
- pytest: 29 passed.
- branch coverage: 95.58%.
- secret scan: zero findings.
- No source diagnostics introduced by the containment changes.

## Azure discovery

Subscription: Azure Green Bier Capital (`3a1a4a94-45a5-4f7c-8ada-97978221052c`).

- Requested resource group `nfl_gbsv_v1.26_az_rg`: not found; it has not been created.
- No Azure resource was created, modified, or deleted.
- `centralus` supports Flex Consumption and is allowed by the subscription policy.
- `centralus` aligns with the existing MLB GBSV prediction resource-group locations.

## Subscription policy requirements

The enforced `GBSV Baseline Governance (Subscription)` initiative requires resource groups to contain these tags:

- `costCenter`
- `workload`
- `owner`
- `environment`

It also restricts resource and resource-group locations to `centralus`, `eastus`, `eastus2`, `southcentralus`, or `global`. It inherits the four governance tags to contained resources and audits storage TLS/HTTPS/public-blob/key-expiration settings and Key Vault soft-delete/purge-protection settings.

Planned compliant values:

- `costCenter=gbsv`
- `workload=nfl-predictions`
- `owner=jb@greenbiercapital.com`
- `environment=dev`

A separate subscription policy currently confines names beginning `nbagbsvv5` to `nba_gbsv_v5_az`; it does not apply to this NFL project. Creating a similar NFL deny policy would be a subscription-level change outside the resource group and requires separate explicit approval.

## Azure containment contract

All project-owned resources that support resource-group placement will be deployed to `nfl_gbsv_v1.26_az_rg` through repeatable azd/Bicep infrastructure. Expected contained resources include the Function App, FC1 plan, storage, Key Vault, Application Insights, Log Analytics, and any user-assigned managed identity.

Not every Azure-related object can live inside a resource group. Microsoft Entra objects, Azure DevOps objects, subscription policy/quota, and role-assignment records are scope-level objects. Any such exception must be documented and separately approved. Role assignments should use the dedicated resource group or contained resource as their narrowest practical scope.

## Repeatability state

The local workspace is repeatable now. Azure deployment is not yet repeatable because `azure.yaml`, Functions host files, and Bicep infrastructure have not been generated. The approved design is recorded in `.azure/deployment-plan.md`; infrastructure generation remains gated before any Azure mutation.
