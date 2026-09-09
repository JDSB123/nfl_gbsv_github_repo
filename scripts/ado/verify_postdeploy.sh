#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${AZURE_RESOURCE_GROUP:-}" ]]; then
  echo "AZURE_RESOURCE_GROUP must be set." >&2
  exit 1
fi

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

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

route_prefix="${AZURE_FUNCTION_ROUTE_PREFIX:-}"
route_prefix="${route_prefix#/}"
route_prefix="${route_prefix%/}"
route_base=""
if [[ -n "$route_prefix" ]]; then
  route_base="/$route_prefix"
fi

health_url="https://${default_host_name}${route_base}/health"
scope_url="https://${default_host_name}${route_base}/scope"
predict_url="https://${default_host_name}${route_base}/predict?game_id=postdeploy-smoke"
picks_url="https://${default_host_name}${route_base}/picks/today?season=2026&lookahead_hours=24"

health_status="$(curl -sS -o "$tmp_dir/health.json" -w "%{http_code}" -H "x-functions-key: $function_key" "$health_url")"
if [[ "$health_status" != "200" ]]; then
  echo "Health endpoint returned HTTP $health_status." >&2
  cat "$tmp_dir/health.json" >&2
  exit 1
fi

scope_status="$(curl -sS -o "$tmp_dir/scope.json" -w "%{http_code}" -H "x-functions-key: $function_key" "$scope_url")"
if [[ "$scope_status" != "200" ]]; then
  echo "Scope endpoint returned HTTP $scope_status." >&2
  cat "$tmp_dir/scope.json" >&2
  exit 1
fi

predict_status="$(curl -sS -o "$tmp_dir/predict.json" -w "%{http_code}" -H "x-functions-key: $function_key" "$predict_url")"
if [[ "$predict_status" != "200" && "$predict_status" != "503" ]]; then
  echo "Predict endpoint returned HTTP $predict_status." >&2
  cat "$tmp_dir/predict.json" >&2
  exit 1
fi

picks_status="$(curl -sS -o "$tmp_dir/picks.json" -w "%{http_code}" -H "x-functions-key: $function_key" "$picks_url")"
if [[ "$picks_status" != "200" && "$picks_status" != "503" ]]; then
  echo "Picks endpoint returned HTTP $picks_status." >&2
  cat "$tmp_dir/picks.json" >&2
  exit 1
fi

python - "$tmp_dir/health.json" "$tmp_dir/scope.json" "$tmp_dir/predict.json" "$predict_status" "$tmp_dir/picks.json" "$picks_status" <<'PY'
import json
import sys

(
  health_path,
  scope_path,
  predict_path,
  predict_status,
  picks_path,
  picks_status,
) = sys.argv[1:]
with open(health_path, "r", encoding="utf-8") as handle:
    health = json.load(handle)
with open(scope_path, "r", encoding="utf-8") as handle:
    scope = json.load(handle)
with open(predict_path, "r", encoding="utf-8") as handle:
    predict = json.load(handle)
with open(picks_path, "r", encoding="utf-8") as handle:
  picks = json.load(handle)

if health.get("status") != "ready":
    raise SystemExit("health payload did not report status=ready")
if health.get("expected_cells_per_game") != 15:
    raise SystemExit("health payload did not report expected_cells_per_game=15")

cells = scope.get("cells")
if scope.get("count") != 15:
    raise SystemExit("scope payload did not report count=15")
if not isinstance(cells, list) or len(cells) != 15:
    raise SystemExit("scope payload did not contain 15 cells")

unique_cells = {(entry.get("segment"), entry.get("market")) for entry in cells}
if len(unique_cells) != 15:
    raise SystemExit("scope payload cells are not 15 unique segment-market pairs")

market_states = predict.get("market_states")
if predict.get("ready") not in {True, False}:
    raise SystemExit("predict payload ready is not boolean")
if predict_status == "503" and predict.get("ready") is not False:
    raise SystemExit("predict fail-closed response did not report ready=false")
if not isinstance(market_states, list) or len(market_states) != 15:
    raise SystemExit("predict payload did not contain 15 market states")

if picks.get("staking_policy") != "PASS":
  raise SystemExit("picks payload staking_policy is not PASS")
if picks.get("official_bet_count") != 0:
  raise SystemExit("picks payload emitted official bets while policy is PASS")
if picks_status == "503" and picks.get("ready") is not False:
  raise SystemExit("picks fail-closed response did not report ready=false")
if picks_status == "200":
  if picks.get("ready") is not True:
    raise SystemExit("picks ready response did not report ready=true")
  if not isinstance(picks.get("games"), list):
    raise SystemExit("picks ready response did not contain games list")

print(
    {
        "function_status": health.get("status"),
        "scope_count": scope.get("count"),
        "unique_cells": len(unique_cells),
        "predict_http_status": int(predict_status),
        "predict_ready": predict.get("ready"),
        "market_states": len(market_states),
        "picks_http_status": int(picks_status),
        "picks_ready": picks.get("ready"),
        "official_bet_count": picks.get("official_bet_count"),
    }
)
PY
