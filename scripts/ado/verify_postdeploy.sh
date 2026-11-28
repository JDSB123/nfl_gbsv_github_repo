#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/function_endpoint_context.sh"
load_function_endpoint_context

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

health_url="https://${default_host_name}${route_base}/api/health"
scope_url="https://${default_host_name}${route_base}/api/scope"
predictions_url="https://${default_host_name}${route_base}/api/predictions"
nfl_api_url="https://${default_host_name}${route_base}/api/nfl"

expected_revision="${EXPECTED_SOURCE_REVISION:-${BUILD_SOURCEVERSION:-}}"
expected_manifest="${EXPECTED_RELEASE_MANIFEST:-}"
if [[ -z "$expected_revision" || ! -f "$expected_manifest" ]]; then
  echo "EXPECTED_SOURCE_REVISION and EXPECTED_RELEASE_MANIFEST are required." >&2
  exit 1
fi

max_wait="${VERIFY_MAX_WAIT_SECONDS:-600}"
max_board_age="${VERIFY_MAX_BOARD_AGE_SECONDS:-28800}"
max_quote_age="${VERIFY_MAX_QUOTE_AGE_SECONDS:-28800}"
if [[ ! "$max_wait" =~ ^[1-9][0-9]*$ ]]; then
  echo "VERIFY_MAX_WAIT_SECONDS must be a positive integer." >&2
  exit 1
fi

fetch_response() {
  local name="$1" url="$2" authenticated="$3" status
  local -a args=(--silent --show-error --connect-timeout 10 --max-time 60)
  if [[ "$authenticated" == "true" ]]; then
    args+=(-H "x-functions-key: $function_key")
  fi
  if ! status="$(curl "${args[@]}" -o "$tmp_dir/$name.json" -w "%{http_code}" "$url")"; then
    echo "$name request failed." >&2
    return 1
  fi
  if [[ "$status" != "200" ]]; then
    echo "$name endpoint returned HTTP $status." >&2
    return 1
  fi
}

# Cold starts and already-queued refreshes may complete after code publication.
# Poll read-only routes; verification never triggers a paid provider capture.
deadline=$((SECONDS + max_wait))
while true; do
  if fetch_response health "$health_url" true &&
     fetch_response scope "$scope_url" true &&
     fetch_response predictions "$predictions_url" true &&
     fetch_response api_nfl "$nfl_api_url" false &&
     python3 "$script_dir/verify_payloads.py" \
       --responses "$tmp_dir" \
       --expected-revision "$expected_revision" \
       --expected-manifest "$expected_manifest" \
       --max-board-age-seconds "$max_board_age" \
       --max-quote-age-seconds "$max_quote_age"; then
    exit 0
  fi
  if (( SECONDS >= deadline )); then
    echo "Deployment failed revision/freshness/usability verification within ${max_wait}s." >&2
    exit 1
  fi
  echo "Waiting for the expected release and fresh usable research data..." >&2
  sleep 15
done
