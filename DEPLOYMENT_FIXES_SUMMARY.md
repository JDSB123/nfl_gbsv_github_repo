# NFL GBSV Deployment Infrastructure Fixes

**Summary**: Fixes all issues identified in the Azure deployment audit (REPORT.md Section 7) to prevent duplicate resource creation and infrastructure bugs.

## Changes Made

### 1. Pin Resource Names & Fail-Safe Guards (Issue #1)

**Files**: `infra/main.bicep`, `infra/resources.bicep`, `infra/main.parameters.json`

- Added `resourceToken` parameter defaulting to `'w4mvyt43ca5us'` (the live production suffix)
- Added `allowNewResourceGroup` parameter (defaults to `false`)
- Implemented resource group guard: Bicep **fails** if RG != `nfl_gbsv_v1.26_az_rg` unless `allowNewResourceGroup=true` is explicitly passed
- Removed computed `uniqueString()` logic that would mint new suffixes for different environments

**Result**: Prevents accidental creation of duplicate Function Apps, storage accounts, Key Vaults, etc.

### 2. Remove 'prod' Environment Stack (Issue #2)

**Files**: `infra/main.parameters.prod.json` (deleted), `.pipelines/nfl-gbsv-deploy.yml`

- **Deleted** `infra/main.parameters.prod.json` which would have created 25 new resources (second RG, empty storage, KV with no secrets)
- Removed `prod` from pipeline environment parameter values
- Simplified pipeline to single dev environment (which is live production)

**Result**: No second stack can be created. The live stack (`azfnw4mvyt43ca5us`, `azstw4mvyt43ca5us`, etc.) is the only target.

### 3. Alerts Configuration (Issue #3)

**Files**: `infra/main.bicep`, `infra/resources.bicep`, `infra/alerts.bicep`, `infra/main.parameters.json`

- Added `alertActionGroupId` parameter pointing to existing `FrontDoor-OnCall` action group
- **Removed** `defaultActionGroup` resource creation (would have created empty `azag*` group with no receivers)
- **Fixed** `nfl-gbsv-function-failures` alert:
  - Changed from metric alert using `FunctionExecutionUnits < 1` (fires on idle, metric not emitted on Flex Consumption)
  - Now uses App Insights query-based alert: `union requests, exceptions | where success == false`
  - Triggers on actual failures (HTTP 5xx or exceptions) instead of idle state

**Result**: Alerts notify the existing on-call team via `FrontDoor-OnCall`. No empty duplicate action groups. Function failure alert is accurate for Flex Consumption.

### 4. Remove Redundant Role Assignment (Issue #4)

**Files**: `infra/resources.bicep`

- **Removed** `roleAssignmentBlobContributor` resource
- Storage Blob Data **Owner** already includes all Contributor permissions

**Result**: One less redundant role assignment in what-if output.

### 5. App Settings Preservation & Deployment Markers (Issue #5)

**Files**: `.pipelines/nfl-gbsv-deploy.yml`

- **Moved** `LAST_KNOWN_GOOD_BUILD_ID` recording to **after** smoke tests pass (was before smoke tests)
- Still write `DEPLOYMENT_COMMIT_SHA` and `DEPLOYMENT_BUILD_ID` immediately after deploy
- Future: Move deployment markers to blob storage or pipeline artifacts (not in app settings) to avoid wholesale overwrites

**Result**: Rollback never redeploys a failed build. Last-known-good is only recorded after verification.

### 6. Fix Pipeline YAML Bugs (Issue #6)

**Files**: `.pipelines/nfl-gbsv-deploy.yml`

- **Fixed** duplicate `steps:` key in deploy job (lines ~250 and ~289) - merged into single block
- **Kept** `check_deployed` "skip if commit already deployed" guard
- **Changed** `skipProvision` default from `false` to `true` (infra runs only when explicitly requested)
- **Moved** `continueOnError: true` from inputs to task level (was in wrong place)
- **Moved** `LAST_KNOWN_GOOD_BUILD_ID` recording to new step after smoke tests

**Result**: Pipeline YAML is valid. Idempotency check works. Rollback targets verified builds.

### 7. Single Pipeline Consolidation (Issue #7)

**Files**: `.pipelines/ci.yml` (deleted)

- **Deleted** unregistered `.pipelines/ci.yml` (duplicated `azure-pipelines.yml` validate stage)
- **Kept** `azure-pipelines.yml` (registered as `nfl-gbsv-ci`, id 12): CI validation + code deploy on main
- **Kept** `.pipelines/nfl-gbsv-deploy.yml` (manual provisioning + deploy pipeline, not yet registered)

**Documented Path**:
- `azure-pipelines.yml` (nfl-gbsv-ci): Runs on every merge to main with `AZD_SKIP_PROVISION=true` (code deploy only)
- `.pipelines/nfl-gbsv-deploy.yml`: Manual-only infra provisioning pipeline (register if needed, or fold provisioning into CI)

**Result**: No duplicate CI validation. Clear separation: CI deploys code, manual pipeline provisions infra.

### 8. Bicep Testing & Linting (Issue #8)

**Files**: `tests/infra/test_bicep_naming.py` (new)

- Added unit tests asserting:
  - Default `resourceToken` parameter = `'w4mvyt43ca5us'` (live suffix)
  - Default RG = `nfl_gbsv_v1.26_az_rg`
  - Computed resource names match live production names
  - RG guard is present in `main.bicep`
  - Redundant `roleAssignmentBlobContributor` is removed
  - No `defaultActionGroup` resource exists
  - Bicep compiles without errors (CI only, skips if `az` not available)
- CI already runs `az bicep build` in `.pipelines/templates/ci-steps.yml`

**Result**: Tests enforce naming invariants. CI validates Bicep on every build.

## Azure DevOps Changes Required (Manual)

**These require Azure DevOps portal or API actions; the agent cannot automate them:**

1. **Add Exclusive Lock to `nfl-gbsv-dev` environment**
   - Navigate to: Pipelines → Environments → `nfl-gbsv-dev` → Approvals and checks
   - Add: **Exclusive Lock** check
   - Optional: Add Approval check for production deploys

2. **Pipeline Registration Decision**
   - Current: `nfl-gbsv-ci` (id 12, `azure-pipelines.yml`) is registered, deploys code only
   - Option A: Keep as-is (CI code-only, manual infra via `.pipelines/nfl-gbsv-deploy.yml`)
   - Option B: Register `.pipelines/nfl-gbsv-deploy.yml` as `nfl-gbsv-deploy` (id TBD) for manual/scheduled infra+code
   - Option C: Fold provisioning into `azure-pipelines.yml` and delete `.pipelines/nfl-gbsv-deploy.yml`

3. **Pre-create `nfl-gbsv-prod` environment (if/when prod is re-enabled)**
   - Add: Approval + Exclusive Lock checks
   - Only if a true separate prod environment is needed in the future

4. **Consolidate GBSV Action Groups (Optional, cross-product)**
   - `FrontDoor-OnCall`, `orchestrator-alerts-prod`, `ncaaf-gbsv-alerts` all have the same recipient
   - Consolidate onto one shared group (e.g., `gbsv-oncall`)
   - Update NCAAF and dashboard Bicep to reference the shared group

## Verification Steps

Run these commands to verify fixes before deploying:

```bash
# 1. Lint and type-check pass
uv run ruff check .
uv run mypy

# 2. All tests pass (including new Bicep naming tests)
uv run pytest tests/infra/test_bicep_naming.py -v

# 3. Bicep compiles without errors
az bicep build --file infra/main.bicep --stdout > /dev/null

# 4. Bicep what-if shows NO new Function App, storage, or Key Vault
az deployment sub what-if \
  --location centralus \
  --template-file infra/main.bicep \
  --parameters infra/main.parameters.json \
  --parameters environmentName=nfl-gbsv-v126-dev \
  --parameters location=centralus \
  --parameters resourceGroupName=nfl_gbsv_v1.26_az_rg

# Expected output:
# - 0 Create for Microsoft.Web/sites (Function App)
# - 0 Create for Microsoft.Storage/storageAccounts
# - 0 Create for Microsoft.KeyVault/vaults
# - Modify for existing azfnw4mvyt43ca5us, azstw4mvyt43ca5us, etc. (tags only)
# - Create for 5 alert rules (if not already present)
# - 0 Create for action groups (uses existing FrontDoor-OnCall)
```

## Rollback Plan

If the new infrastructure changes cause issues:

1. **Code rollback**: `azure-pipelines.yml` CI pipeline already has rollback gate (manual validation on failure)
2. **Infra rollback**: The live resources are only **modified** (tags), never deleted/recreated, so no rollback needed
3. **Emergency**: Set `skipProvision=true` in pipeline and redeploy last known-good code commit

## References

- Audit Report: `REPORT_c00f.md` (uploaded, Section 7)
- What-if outputs: `whatif_sub_prod_efff.json`, `whatif_group_dev_c0bc.json`
- Azure Resources: Subscription `3a1a4a94-45a5-4f7c-8ada-97978221052c`, RG `nfl_gbsv_v1.26_az_rg`
- Live Function App: `azfnw4mvyt43ca5us` (Central US, Flex Consumption)
- Dashboard API URL: `https://azfnw4mvyt43ca5us.azurewebsites.net` (NFL_API_URL in orchestrator)

## Author

Cloud Agent (cursor/fix-duplicate-resources-264b)
Date: 2026-10-11
