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
board_url="https://${default_host_name}${route_base}/api/nfl"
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
# The App Service front end drops HTTP responses after ~230 s while the board-only
# rebuild keeps running server-side (observed 55-286 s). When the response is lost
# (curl timeout or 502/504), poll the published board for durable publication of a
# board built by this release instead of failing.
publish_wait="${REFRESH_PUBLISH_WAIT_SECONDS:-900}"
if [[ ! "$publish_wait" =~ ^[1-9][0-9]*$ ]]; then
  echo "REFRESH_PUBLISH_WAIT_SECONDS must be a positive integer." >&2
  exit 1
fi

wait_for_published_board() {
  local requested_epoch="$1" poll_deadline=$((SECONDS + publish_wait)) board_status
  echo "Board rebuild response was lost; polling the published board for up to ${publish_wait}s." >&2
  while (( SECONDS < poll_deadline )); do
    sleep 20
    board_status="$(curl --silent --show-error --connect-timeout 10 --max-time 60 \
      -H "x-functions-key: $function_key" -o "$tmp_dir/board.json" -w '%{http_code}' \
      "$board_url")" || board_status="000"
    if [[ "$board_status" == "200" ]] &&
       python - "$tmp_dir/board.json" "$requested_epoch" "$expected_revision" <<'PY'
import json
import sys
from datetime import datetime

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        board = json.load(handle)
    generated = datetime.fromisoformat(str(board.get("generated_at_utc")))
    valid = (
        isinstance(board, dict)
        and generated.timestamp() >= float(sys.argv[2])
        and board.get("staking_policy") == "PASS"
        and bool(board.get("run_id"))
        and bool(board.get("board_sha256"))
        and (board.get("release") or {}).get("source_revision") == sys.argv[3]
    )
except (OSError, ValueError, TypeError):
    valid = False
if not valid:
    raise SystemExit(1)
print(json.dumps({"status": "published", "mode": "board_only", "run_id": board["run_id"]}))
PY
    then
      return 0
    fi
  done
  echo "No board published by release $expected_revision within ${publish_wait}s; release verification must not be skipped." >&2
  return 1
}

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
    requested_epoch="$(date -u +%s)"
    if ! refresh_status="$(curl --silent --show-error --connect-timeout 10 --max-time 240 \
      -X POST -H "x-functions-key: $function_key" -o "$tmp_dir/refresh.json" \
      -w '%{http_code}' "$refresh_url")"; then
      refresh_status="000"
    fi
    if [[ "$refresh_status" == "000" || "$refresh_status" == "502" || "$refresh_status" == "504" ]]; then
      wait_for_published_board "$requested_epoch" && exit 0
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
