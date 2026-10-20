#!/usr/bin/env bash
# Explicit release action: rebuild from stored odds, then leave verification read-only.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
expected_revision="${EXPECTED_SOURCE_REVISION:-${BUILD_SOURCEVERSION:-}}"
expected_manifest="${EXPECTED_RELEASE_MANIFEST:-}"
if [[ -z "$expected_revision" || ! -f "$expected_manifest" ]]; then
  echo "EXPECTED_SOURCE_REVISION and EXPECTED_RELEASE_MANIFEST are required." >&2
  exit 1
fi

source "$script_dir/function_endpoint_context.sh"
load_function_endpoint_context

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
health_url="https://${default_host_name}${route_base}/api/health"
refresh_url="https://${default_host_name}${route_base}/api/pipeline/trigger?board_only=true&force=true"
# Omission uses the server's current NFL season, including the January/February rollover.
if [[ -n "${DEPLOYMENT_SEASON:-}" ]]; then
  if [[ ! "$DEPLOYMENT_SEASON" =~ ^20[0-9][0-9]$ ]]; then
    echo "DEPLOYMENT_SEASON must be a four-digit NFL season." >&2
    exit 1
  fi
  refresh_url+="&season=$DEPLOYMENT_SEASON"
fi
# Scheduled model work can hold the renewable writer lease for about 70 minutes.
# Wait for its normal release; never bypass the lease to satisfy deployment.
# Keep the verify_production job budget above this bounded 90-minute wait.
max_wait="${REFRESH_MAX_WAIT_SECONDS:-5400}"
if [[ ! "$max_wait" =~ ^[1-9][0-9]*$ ]]; then
  echo "REFRESH_MAX_WAIT_SECONDS must be a positive integer." >&2
  exit 1
fi

started=$SECONDS
deadline=$((started + max_wait))
echo "Release board wait budget: ${max_wait}s; active writer leases will not be bypassed."
while true; do
  health_status="$(curl --silent --show-error --connect-timeout 10 --max-time 60 \
    -H "x-functions-key: $function_key" -o "$tmp_dir/health.json" -w '%{http_code}' \
    "$health_url")" || health_status="000"
  if [[ "$health_status" == "200" ]] &&
     python "$script_dir/verify_payloads.py" --health-only \
       --responses "$tmp_dir" --expected-revision "$expected_revision" \
       --expected-manifest "$expected_manifest"; then
    echo "Rebuilding the NFL board from stored odds for release $expected_revision."
    if ! refresh_status="$(curl --silent --show-error --connect-timeout 10 --max-time 230 \
      -X POST -H "x-functions-key: $function_key" -o "$tmp_dir/refresh.json" \
      -w '%{http_code}' "$refresh_url")"; then
      echo "Board rebuild response was not received; release verification must not be skipped." >&2
      exit 1
    fi
    if [[ "$refresh_status" == "200" ]]; then
      python - "$tmp_dir/refresh.json" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        response = json.load(handle)
    valid = (
        isinstance(response, dict)
        and response.get("status") == "executed"
        and response.get("mode") == "board_only"
        and response.get("publication") == "published"
        and response.get("staking_policy") == "PASS"
        and isinstance(response.get("persisted_blob_count"), int)
        and response["persisted_blob_count"] > 0
        and bool(response.get("run_id"))
        and bool(response.get("board_sha256"))
    )
except (OSError, ValueError):
    valid = False
if not valid:
    raise SystemExit("Board rebuild did not confirm durable publication of PASS-only output.")
print(json.dumps({"status": "published", "mode": "board_only", "run_id": response["run_id"]}))
PY
      exit 0
    fi
    if [[ "$refresh_status" != "409" ]]; then
      echo "Board rebuild failed with HTTP $refresh_status; no capture fallback is permitted." >&2
      exit 1
    fi
    echo "Board rebuild lease is held; waiting without bypassing the lock ($((SECONDS - started))s elapsed of ${max_wait}s)." >&2
  else
    echo "Waiting for the expected worker release before rebuilding the board." >&2
  fi
  if (( SECONDS >= deadline )); then
    echo "Expected release or board rebuild lease unavailable after ${max_wait}s." >&2
    exit 1
  fi
  sleep 15
done
