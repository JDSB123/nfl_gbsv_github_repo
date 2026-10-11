# PR #528 Completion Steps

**PR**: https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/528
**Branch**: `cursor/fix-duplicate-resources-264b`
**Target**: `main`

## Auto-Complete Command

Run this command to set auto-complete (merges when all CI checks pass):

```bash
az repos pr update --id 528 \
  --org https://dev.azure.com/greenbiercapital \
  --project gbsv-dashboard \
  --auto-complete true \
  --squash true \
  --delete-source-branch true
```

Or via Azure DevOps portal:
1. Navigate to PR #528
2. Click "Set auto-complete"
3. Select merge type: Squash commit
4. Check "Delete branch after merging"
5. Confirm

---

## CI Pipeline Verification

The PR should trigger `nfl-gbsv-ci` (pipeline id 12, `azure-pipelines.yml`):

### Expected CI Steps:
1. ✅ Ruff lint (`uv run ruff check .`)
2. ✅ Mypy type check (`uv run mypy`)
3. ✅ Pytest with coverage (includes new `tests/infra/test_bicep_naming.py`)
4. ✅ Secret scan (`scripts/secret_scan.py`)
5. ✅ pip-audit vulnerability scan
6. ✅ **Bicep build** (`az bicep build --file infra/main.bicep`)
7. ✅ Function package validation

### Verify Exit Codes:

After CI runs, check that all steps succeeded:

```bash
# In the CI logs, verify each step shows:
# Ruff: "All checks passed!" (exit 0)
# Mypy: "Success: no issues found" (exit 0)
# Pytest: "passed" (exit 0)
# Bicep: "az bicep build" completed (exit 0)
```

---

## Post-Merge Actions

### 1. Azure DevOps Environment Configuration

**Required** (prevents concurrent deploys):

```bash
# Add Exclusive Lock to nfl-gbsv-dev environment
# Portal: Pipelines → Environments → nfl-gbsv-dev → Approvals and checks → Add check → Exclusive Lock
```

Or via REST API:
```bash
# Get environment ID
ENV_ID=$(az rest --method get \
  --url "https://dev.azure.com/greenbiercapital/gbsv-dashboard/_apis/distributedtask/environments?name=nfl-gbsv-dev&api-version=7.1" \
  --query "value[0].id" -o tsv)

# Add exclusive lock check
az rest --method post \
  --url "https://dev.azure.com/greenbiercapital/gbsv-dashboard/_apis/pipelines/checks/configurations?api-version=7.1-preview.1" \
  --body '{
    "type": "ExclusiveLock",
    "settings": {
      "timeout": 43200
    },
    "resource": {
      "type": "environment",
      "id": "'$ENV_ID'"
    }
  }'
```

### 2. Pipeline Registration Strategy

**Current state** (after PR merges):
- `nfl-gbsv-ci` (id 12, `azure-pipelines.yml`): CI validation + code deploy (`AZD_SKIP_PROVISION=true`)
- `.pipelines/nfl-gbsv-deploy.yml`: Manual infra provisioning (not registered)

**Options**:

**A) Keep as-is** (recommended for now):
- CI deploys code only on merge
- Infra provisioned manually via unregistered YAML when needed
- Clearest separation of concerns

**B) Register deploy pipeline**:
```bash
# Create new pipeline definition pointing to nfl-gbsv-deploy.yml
# Portal: Pipelines → New pipeline → Azure Repos Git → nfl_gbsv_AZDO → Existing Azure Pipelines YAML file
# Select: .pipelines/nfl-gbsv-deploy.yml
# Name: nfl-gbsv-deploy
# Set trigger: none (manual only)
```

**C) Consolidate into CI** (more complex):
- Merge `.pipelines/nfl-gbsv-deploy.yml` provisioning into `azure-pipelines.yml`
- Delete deploy.yml
- Add parameter to CI for `skipProvision` (default true)

**Decision**: Choose option and document in DEPLOYMENT.md runbook.

### 3. Verify Bicep What-If (First Provision After Merge)

Before running `azd provision` or the deploy pipeline with `skipProvision=false`:

```bash
# Run what-if to confirm no duplicate resources
az deployment sub what-if \
  --location centralus \
  --template-file infra/main.bicep \
  --parameters infra/main.parameters.json \
  --parameters environmentName=nfl-gbsv-v126-dev \
  --parameters location=centralus \
  --parameters resourceGroupName=nfl_gbsv_v1.26_az_rg

# Expected output:
# - 0 Create for Microsoft.Web/sites (azfnw4mvyt43ca5us)
# - 0 Create for Microsoft.Storage/storageAccounts (azstw4mvyt43ca5us)
# - 0 Create for Microsoft.KeyVault/vaults (azkvw4mvyt43ca5us)
# - Modify (tags only) for all existing resources
# - Create for 5 alert rules (nfl-gbsv-failed-requests, -exception-spike, -function-failures, -stale-odds, -low-quota)
# - 0 Create for Microsoft.Insights/actionGroups (uses existing FrontDoor-OnCall)
# - 0 Create for redundant roleAssignmentBlobContributor
```

### 4. First Provision Test (Optional)

If needed to apply alert rules or verify no side effects:

```bash
# Option 1: Via azd (recommended for local test)
export AZD_ENV_NAME="nfl-gbsv-v126-dev"
export AZURE_LOCATION="centralus"
export AZURE_RESOURCE_GROUP="nfl_gbsv_v1.26_az_rg"
export AZURE_RESOURCE_TOKEN="w4mvyt43ca5us"
azd provision --preview  # Dry run first
azd provision            # Apply if preview looks good

# Option 2: Via deploy pipeline
# Trigger .pipelines/nfl-gbsv-deploy.yml manually
# Set parameters: environment=dev, skipProvision=false
# Monitor: all steps should succeed, no new Function App/storage/KV created
```

---

## Rollback Plan

If issues arise post-merge:

1. **Code-only rollback** (revert merge commit):
   ```bash
   git revert <merge-commit-sha>
   git push origin main
   ```
   CI will redeploy previous code (infra unchanged).

2. **Infra unchanged**: No rollback needed. The fixes only **prevent** duplicate creation; they don't modify existing resources (only tags).

3. **Emergency**: Set `skipProvision=true` in pipeline vars and redeploy last known-good code.

---

## Success Criteria

✅ PR CI checks pass (ruff, mypy, pytest, Bicep build)
✅ PR merged to main
✅ Exclusive Lock added to `nfl-gbsv-dev` environment
✅ Pipeline strategy documented (option A/B/C above)
✅ What-if confirms 0 new Function App/storage/KV
✅ First provision applies alerts with no duplicate resources

---

## Reference Documents

- Full details: `DEPLOYMENT_FIXES_SUMMARY.md`
- Audit report: `REPORT_c00f.md` Section 7
- PR: https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/528
- Live resources: RG `nfl_gbsv_v1.26_az_rg`, Function App `azfnw4mvyt43ca5us`
