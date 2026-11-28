#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${AZD_ENV_NAME:-}" ]]; then
  echo "AZD_ENV_NAME must be set." >&2
  exit 1
fi

if [[ -z "${AZURE_LOCATION:-}" ]]; then
  echo "AZURE_LOCATION must be set." >&2
  exit 1
fi

if [[ -z "${AZURE_RESOURCE_GROUP:-}" ]]; then
  echo "AZURE_RESOURCE_GROUP must be set." >&2
  exit 1
fi

# This script deploys to the dedicated live NFL production stack.
allowed_rg="nfl_gbsv_v1.26_az_rg"
allow_new_rg="${ALLOW_NEW_RESOURCE_GROUP:-false}"
if [[ "$AZURE_RESOURCE_GROUP" != "$allowed_rg" && "$allow_new_rg" != "true" ]]; then
  echo "ERROR: Refusing to deploy to resource group '$AZURE_RESOURCE_GROUP'." >&2
  echo "The live production resource group is '$allowed_rg'." >&2
  echo "To override this guard, set ALLOW_NEW_RESOURCE_GROUP=true" >&2
  exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
cd "$repo_root"

if [[ -z "${FUNCTION_PACKAGE:-}" || -z "${DEPLOYMENT_COMMIT_SHA:-}" ]]; then
  echo "FUNCTION_PACKAGE and DEPLOYMENT_COMMIT_SHA are required; deploy a validated package." >&2
  exit 1
fi
python scripts/ado/package_release.py verify \
  --package "$FUNCTION_PACKAGE" --expected-revision "$DEPLOYMENT_COMMIT_SHA"
echo "Deploying validated NFL production release $DEPLOYMENT_COMMIT_SHA to $AZURE_RESOURCE_GROUP."

if ! command -v azd >/dev/null 2>&1; then
  echo "Installing Azure Developer CLI (azd)..."
  curl -fsSL https://aka.ms/install-azd.sh | bash
  export PATH="$HOME/.azd/bin:$PATH"
fi

echo "Using azd version: $(azd version | tr '\n' ' ')"

# In CI, authenticate azd explicitly: Azure Pipelines (AzureCLI task) or GitHub Actions (OIDC).
if [[ -n "${servicePrincipalId:-}" && -n "${tenantId:-}" ]]; then
  if ! azd auth login \
    --client-id "$servicePrincipalId" \
    --tenant-id "$tenantId" \
    --federated-credential-provider azure-pipelines \
    --no-prompt; then
    if [[ -n "${servicePrincipalKey:-}" ]]; then
      azd auth login \
        --client-id "$servicePrincipalId" \
        --tenant-id "$tenantId" \
        --client-secret "$servicePrincipalKey" \
        --no-prompt
    else
      echo "Unable to authenticate azd with Azure Pipelines federated credentials." >&2
      exit 1
    fi
  fi
elif [[ "${GITHUB_ACTIONS:-}" == "true" && -n "${AZURE_CLIENT_ID:-}" && -n "${AZURE_TENANT_ID:-}" ]]; then
  # GitHub Actions: exchange the job's OIDC token (permissions: id-token: write)
  # for the Entra app's workload identity federation credential.
  azd auth login \
    --client-id "$AZURE_CLIENT_ID" \
    --tenant-id "$AZURE_TENANT_ID" \
    --federated-credential-provider github \
    --no-prompt
elif ! azd auth login --check-status >/dev/null 2>&1; then
  echo "azd has no active authentication context." >&2
  exit 1
fi

if ! azd env select "$AZD_ENV_NAME" >/dev/null 2>&1; then
  azd env new "$AZD_ENV_NAME" --no-prompt
fi

subscription_id="${AZURE_SUBSCRIPTION_ID:-$(az account show --query id -o tsv)}"
tenant_id="${AZURE_TENANT_ID:-$(az account show --query tenantId -o tsv)}"

azd env set AZURE_ENV_NAME "$AZD_ENV_NAME"
azd env set AZURE_LOCATION "$AZURE_LOCATION"
azd env set AZURE_RESOURCE_GROUP "$AZURE_RESOURCE_GROUP"
azd env set AZURE_SUBSCRIPTION_ID "$subscription_id"
azd env set AZURE_TENANT_ID "$tenant_id"

# Code-only is the default for ALL branches, including main. Infrastructure
# changes require a separately reviewed, explicit AZD_SKIP_PROVISION=false run.
# Never force a provision just because the build is on main.
skip_provision="${AZD_SKIP_PROVISION:-true}"
case "${skip_provision,,}" in
  true) should_provision=false ;;
  false) should_provision=true ;;
  *)
    echo "ERROR: AZD_SKIP_PROVISION must be true or false." >&2
    exit 2
    ;;
esac

if [[ "$should_provision" == "true" ]]; then
  # Run what-if check to guard against unintended changes
  echo "Running provision what-if analysis..."
  set +e
  WHAT_IF_OUTPUT=$(azd provision --preview --no-prompt 2>&1)
  PREVIEW_EXIT=$?
  set -e
  echo "$WHAT_IF_OUTPUT"
  
  if [[ $PREVIEW_EXIT -ne 0 ]]; then
    echo "ERROR: Provision preview failed with exit code $PREVIEW_EXIT."
    echo "Review the output above and fix the bicep before deploying."
    exit 1
  fi
  
  # Check for resource creations (should be 0 for production)
  # azd provision --preview output format: "  Create :", "  Delete :", "  Modify :", "  Skip :"
  # Lines show operation type with indentation
  if echo "$WHAT_IF_OUTPUT" | grep -qE "^\s+Create\s*:"; then
    echo "ERROR: Provision what-if detected resource creations."
    echo "Production infrastructure must not create new resources."
    echo "Review the what-if output above and fix the bicep before deploying."
    exit 1
  fi
  
  # Check for resource deletions (should be 0 for production)
  if echo "$WHAT_IF_OUTPUT" | grep -qE "^\s+Delete\s*:"; then
    echo "ERROR: Provision what-if detected resource deletions."
    echo "Production infrastructure must not delete resources."
    echo "Review the what-if output above and fix the bicep before deploying."
    exit 1
  fi
  
  # Expected: Modify operations for app settings update (GBSV_NFL_ENV: dev -> production)
  echo "What-if analysis passed: no resource deletions or creations detected."
  echo "Proceeding with provisioning (expected Modify operations for app settings)."
  azd provision --no-prompt
else
  echo "Code-only release: skipping infrastructure provisioning (AZD_SKIP_PROVISION=true)."
fi

# Wait for any in-flight SCM (Kudu) deployment to finish before publishing.
# azd's zip publish fails with `409 DeploymentConflictException` when a prior
# deployment is still running; polling here avoids that race deterministically.
wait_for_scm_idle() {
  local app="$1"
  local max_wait="${2:-300}"
  local waited=0
  while (( waited < max_wait )); do
    local token latest complete
    token="$(az account get-access-token --resource https://management.core.windows.net/ --query accessToken -o tsv 2>/dev/null || true)"
    if [[ -z "$token" ]]; then
      return 0
    fi
    latest="$(curl -s -H "Authorization: Bearer $token" \
      "https://${app}.scm.azurewebsites.net/api/deployments/latest" 2>/dev/null || true)"
    if [[ -z "$latest" || "$latest" == "null" ]]; then
      return 0
    fi
    complete="$(printf '%s' "$latest" | python3 -c 'import sys, json
try:
    print(str(json.load(sys.stdin).get("complete", True)).lower())
except Exception:
    print("true")' 2>/dev/null || echo true)"
    if [[ "$complete" == "true" ]]; then
      return 0
    fi
    echo "Waiting for in-flight SCM deployment on ${app} to complete (${waited}s elapsed)..."
    sleep 15
    waited=$(( waited + 15 ))
  done
  echo "Timed out after ${max_wait}s waiting for SCM to become idle; proceeding." >&2
  return 0
}

# Publish with bounded retries. On failure (typically a 409 conflict from a stuck
# deployment), restart the app to clear the lock, wait for idle, then retry.
deploy_api_with_retry() {
  local app="$1"
  local rg="$2"
  local attempts=3 i
  for (( i=1; i<=attempts; i++ )); do
    wait_for_scm_idle "$app" 300
    if azd deploy api --from-package "$FUNCTION_PACKAGE" --no-prompt; then
      return 0
    fi
    echo "azd deploy api attempt ${i}/${attempts} failed." >&2
    if (( i < attempts )); then
      echo "Clearing deployment lock via '${app}' restart before retry..." >&2
      az functionapp restart --name "$app" --resource-group "$rg" || true
      sleep 20
    fi
  done
  echo "azd deploy api failed after ${attempts} attempts." >&2
  return 1
}

if [[ -n "${AZURE_FUNCTION_NAME:-}" ]]; then
  deploy_api_with_retry "$AZURE_FUNCTION_NAME" "$AZURE_RESOURCE_GROUP"
else
  echo "AZURE_FUNCTION_NAME not set; deploying without SCM-idle guard." >&2
  azd deploy api --from-package "$FUNCTION_PACKAGE" --no-prompt
fi
azd show
