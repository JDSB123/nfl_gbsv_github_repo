#!/usr/bin/env bash
# Shared read-only endpoint and Function-key resolution for release scripts.

trim() {
  local value="${1:-}"
  value="${value//$'\r'/}"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  if [[ "$value" == "None" || "$value" == "null" ]]; then
    value=""
  fi
  printf '%s' "$value"
}

resolve_function_app_name() {
  if [[ -n "${AZURE_FUNCTION_NAME:-}" ]]; then
    echo "$AZURE_FUNCTION_NAME"
    return 0
  fi

  mapfile -t discovered_apps < <(az functionapp list -g "$AZURE_RESOURCE_GROUP" --query "[].name" -o tsv)

  if [[ "${#discovered_apps[@]}" -eq 1 ]]; then
    echo "${discovered_apps[0]}"
    return 0
  fi

  if [[ "${#discovered_apps[@]}" -eq 0 ]]; then
    echo "No Function App found in resource group $AZURE_RESOURCE_GROUP." >&2
    return 1
  fi

  echo "Multiple Function Apps found in resource group $AZURE_RESOURCE_GROUP." >&2
  echo "Set AZURE_FUNCTION_NAME to select one explicitly." >&2
  return 1
}

resolve_default_host_name() {
  local function_app_name="$1"
  local host=""

  host="$(trim "$(az functionapp show -g "$AZURE_RESOURCE_GROUP" -n "$function_app_name" --query "defaultHostName" -o tsv 2>/dev/null || true)")"
  if [[ -z "$host" ]]; then
    host="$(trim "$(az functionapp show -g "$AZURE_RESOURCE_GROUP" -n "$function_app_name" --query "properties.defaultHostName" -o tsv 2>/dev/null || true)")"
  fi
  if [[ -z "$host" ]]; then
    host="${function_app_name}.azurewebsites.net"
    echo "WARN: ARM defaultHostName empty for $function_app_name; using $host" >&2
  fi
  echo "$host"
}

resolve_function_key() {
  local function_app_name="$1"
  local function_key=""

  function_key="$(trim "$(az functionapp keys list -g "$AZURE_RESOURCE_GROUP" -n "$function_app_name" --query "functionKeys.default" -o tsv 2>/dev/null || true)")"
  if [[ -z "$function_key" ]]; then
    function_key="$(trim "$(az functionapp keys list -g "$AZURE_RESOURCE_GROUP" -n "$function_app_name" --query "masterKey" -o tsv 2>/dev/null || true)")"
  fi

  if [[ -z "$function_key" && -n "${AZURE_SUBSCRIPTION_ID:-}" ]] && command -v azd >/dev/null 2>&1; then
    function_key="$(python - "$AZURE_SUBSCRIPTION_ID" "$AZURE_RESOURCE_GROUP" "$function_app_name" "${AZURE_TENANT_ID:-}" <<'PY'
import json
import subprocess
import sys
import urllib.request

subscription_id, resource_group, function_app_name, tenant_id = sys.argv[1:]
command = ["azd", "auth", "token", "--scope", "https://management.azure.com/.default"]
if tenant_id:
    command.extend(["--tenant-id", tenant_id])
token_result = subprocess.run(command, capture_output=True, text=True, check=False)
if token_result.returncode != 0:
    raise SystemExit(0)
raw_token = token_result.stdout.strip()
try:
    token_payload = json.loads(raw_token)
    token = (
        token_payload.get("token")
        or token_payload.get("accessToken")
        or token_payload.get("access_token")
    )
except json.JSONDecodeError:
    token = raw_token
if not token:
    raise SystemExit(0)
url = (
    "https://management.azure.com/subscriptions/"
    f"{subscription_id}/resourceGroups/{resource_group}/providers/"
    f"Microsoft.Web/sites/{function_app_name}/host/default/listKeys?api-version=2022-03-01"
)
request = urllib.request.Request(url, method="POST")
request.add_header("Authorization", f"Bearer {token}")
request.add_header("Content-Type", "application/json")
try:
    with urllib.request.urlopen(request, data=b"{}", timeout=60) as response:
        payload = json.load(response)
except Exception:
    raise SystemExit(0)
function_keys = payload.get("functionKeys")
key = function_keys.get("default") if isinstance(function_keys, dict) else None
key = key or payload.get("masterKey")
if key:
    print(key)
PY
)"
  fi

  trim "$function_key"
}

load_function_endpoint_context() {
  if [[ -z "${AZURE_RESOURCE_GROUP:-}" ]]; then
    echo "AZURE_RESOURCE_GROUP must be set." >&2
    return 1
  fi

  function_app_name="$(resolve_function_app_name)"
  default_host_name="$(resolve_default_host_name "$function_app_name")"

  if [[ -z "$default_host_name" ]]; then
    echo "Unable to resolve default hostname for Function App $function_app_name." >&2
    exit 1
  fi

  function_key="$(resolve_function_key "$function_app_name")"

  if [[ -z "$function_key" ]]; then
    echo "Could not resolve a function or host key for $function_app_name." >&2
    exit 1
  fi

  route_prefix="${AZURE_FUNCTION_ROUTE_PREFIX:-}"
  route_prefix="${route_prefix#/}"
  route_prefix="${route_prefix%/}"
  route_base=""
  if [[ -n "$route_prefix" ]]; then
    route_base="/$route_prefix"
  fi

}
