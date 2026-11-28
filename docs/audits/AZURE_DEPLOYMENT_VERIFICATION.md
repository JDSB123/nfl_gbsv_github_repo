# Azure Deployment Verification

Verified: 2026-08-14 UTC

## Latest redeployment verification

Verified: 2026-08-20 UTC

- Source commits: `e9d15da` (odds observation coverage reporting) and `703a4f9`
   (deployment-package exclusion).
- Target: dedicated `nfl-gbsv-v126-dev` environment in
   `nfl_gbsv_v1.26_az_rg`; the authenticated subscription and tenant matched the
   deployment target.
- `azd provision --preview --no-prompt` completed before the idempotent
   `azd provision --no-prompt`; no resource deletion was requested or performed.
- `azd deploy api --no-prompt` completed successfully in 1 minute 20 seconds.
- The Function App reports `Running`, HTTPS-only, and Python runtime `3.14`.
- Anonymous `health` and `scope` requests returned HTTP 401. Requests using a
   transient, non-printed function key returned HTTP 200. The health payload was
   `ready`; the scope payload reported exactly 15 cells (15 segment entries and
   15 market entries).
- Azure lists exactly the `health` and `scope` functions.

Reproducible deployment commands:

```text
azd env select nfl-gbsv-v126-dev
azd provision --preview --no-prompt
azd provision --no-prompt
azd deploy api --no-prompt
```

## Provider secret configuration

Verified: 2026-08-20 UTC

- The dedicated Key Vault contains the two provider secret records; their values
   were read only from ignored local configuration and never printed or committed.
- The Function App uses its existing user-assigned managed identity for Key Vault
   references. Both deployed provider application settings contain Key Vault
   references rather than secret values.
- Authenticated `health` returned HTTP 200 and reported The Odds API and Virtual
   Crossing as `configured`.
- The authenticated The Odds API health/current-event probe returned HTTP 200,
   272 NFL events, and quota-header names. It does not assert bookmaker-level
   15-cell coverage or historical entitlement.
- Virtual Crossing local live capability probe now succeeded for two resolved
   venues (`BAL00`, `ATL97`) with 48 hourly observations each; evidence is
   preserved under `docs/audits/readiness/2026-08-21/provider_probe_virtual_crossing.json`.
   Historical-forecast entitlement is still unproven.

## Deployment target

- Subscription: Azure Green Bier Capital (`3a1a4a94-45a5-4f7c-8ada-97978221052c`)
- Tenant: Green Bier Capital (`18ee0910-417d-4a81-a3f5-7945bdbd5a78`)
- Resource group: `nfl_gbsv_v1.26_az_rg`
- Location: `centralus`
- Azure Developer CLI environment: `nfl-gbsv-v126-dev`
- Service endpoint: `https://azfnw4mvyt43ca5us.azurewebsites.net/`

## Complete project resource inventory

Azure Resource Graph considered all accessible subscriptions and found eight
matching project resources. All eight reside in the dedicated resource group;
none were found outside it.

| Resource | Type | Location | State |
| --- | --- | --- | --- |
| `azfnw4mvyt43ca5us` | Function App | Central US | Running and verified |
| `azplnw4mvyt43ca5us` | Flex Consumption plan | Central US | Succeeded |
| `azstw4mvyt43ca5us` | Storage account | Central US | Succeeded |
| `azkvw4mvyt43ca5us` | Key Vault | Central US | Succeeded |
| `azidw4mvyt43ca5us` | User-assigned managed identity | Central US | Available |
| `azaiw4mvyt43ca5us` | Application Insights | Central US | Succeeded |
| `azlogw4mvyt43ca5us` | Log Analytics workspace | Central US | Succeeded |
| `Failure Anomalies - azaiw4mvyt43ca5us` | Smart detector alert rule | Global | App Insights-managed |

The seven authored resources carry the complete workload tag set. The
App Insights-managed alert carries the four mandatory governance tags inherited
by subscription policy. Every resource has `costCenter=gbsv`,
`workload=nfl-predictions`, `owner=jb@greenbiercapital.com`, and
`environment=dev`.

## Runtime and endpoint verification

- Hosting plan: `FC1` / `FlexConsumption`; Linux Function App.
- Runtime: Python 3.14 through `functionAppConfig.runtime`.
- Deployment package: dedicated blob container with user-assigned identity authentication.
- Indexed functions: exactly `health` and `scope`.
- Anonymous `health` and `scope` requests: HTTP 401.
- Key-authenticated `health`: HTTP 200 and `status=ready`.
- Key-authenticated `scope`: HTTP 200, NFL only, exactly 15 unique cells.
- Provider state: The Odds API and Virtual Crossing are both `configured` through
   Key Vault-referenced application settings.
- Function keys were held only in a transient shell variable and were not printed or persisted.

## Security and role verification

- Storage: TLS 1.2, shared-key access disabled, public blob access disabled.
- Key Vault: role-based access enabled, soft delete enabled, purge protection enabled.
- Function App: HTTPS only; diagnostic setting sends all logs and metrics to the contained workspace.
- Managed identity `azidw4mvyt43ca5us` has only resource-scoped data-plane roles:
  - Storage Blob Data Owner
  - Storage Blob Data Contributor
  - Storage Queue Data Contributor
  - Storage Table Data Contributor
  - Key Vault Secrets User
  - Monitoring Metrics Publisher
- No generic application-identity Contributor or Owner assignment exists.

## Telemetry verification

Workspace Application Insights traces confirmed:

- Two functions loaded.
- Both HTTP routes mapped.
- `Functions.health` succeeded in 13 milliseconds.
- `Functions.scope` succeeded in 12 milliseconds.
- The health trace recorded the expected 15-cell invariant.

## Deployment attempts and recovery

1. FC1 rejected the redundant legacy `FUNCTIONS_WORKER_RUNTIME` setting. It was
   removed because runtime is defined in `functionAppConfig`; the corrected
   infrastructure was fully revalidated and provisioned idempotently.
2. The first successful application upload indexed zero functions. Telemetry
   identified `ModuleNotFoundError: No module named 'gbsv_nfl'` even though the
   package contained `src/gbsv_nfl` and the app setting contained `PYTHONPATH`.
   The entry point now bootstraps its packaged source directory before imports.
3. All gates and the authoritative validation workflow passed again. The
   application-only redeployment succeeded, both functions indexed, authenticated
   endpoint checks passed, and telemetry confirmed successful execution.

No shared Azure resource was modified or deleted. No cleanup command was needed;
all recovery was idempotent and remained inside the dedicated resource group.
