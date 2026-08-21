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

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
cd "$repo_root"

if ! command -v azd >/dev/null 2>&1; then
  echo "Installing Azure Developer CLI (azd)..."
  curl -fsSL https://aka.ms/install-azd.sh | bash
  export PATH="$HOME/.azd/bin:$PATH"
fi

echo "Using azd version: $(azd version | tr '\n' ' ')"

# In CI, authenticate azd explicitly from the AzureCLI task context.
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

if [[ "${AZD_PREVIEW:-true}" == "true" ]]; then
  azd provision --preview --no-prompt
fi

if [[ "${AZD_SKIP_PROVISION:-false}" != "true" ]]; then
  azd provision --no-prompt
fi
azd deploy api --no-prompt
azd show
