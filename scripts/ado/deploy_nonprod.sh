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

azd provision --no-prompt
azd deploy api --no-prompt
azd show
