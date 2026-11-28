#!/usr/bin/env bash
# Versioned SQL migrations for the observation store, applied by the release.
# 2026-11-16 readiness_index: resumable ONLINE quote_ts index (built in <=3-min
# slices; each call starts or resumes it). Never runs on a request or timer path.
# A build that has not finished within the budget stays paused and resumes on the
# next release; readiness keeps its canonical JSON read until the index is ready.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/function_endpoint_context.sh"
load_function_endpoint_context

budget="${SQL_MIGRATION_MAX_SECONDS:-1800}"
url="https://${default_host_name}${route_base}/api/admin/sql-migrate?action=readiness_index&max_minutes=3"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
deadline=$((SECONDS + budget))
while (( SECONDS < deadline )); do
  status="$(curl --silent --show-error --connect-timeout 10 --max-time 225 -X POST \
    -H "x-functions-key: $function_key" -o "$tmp" -w '%{http_code}' "$url")" || status="000"
  if [[ "$status" != "200" ]]; then
    echo "readiness_index step returned HTTP $status; retrying" >&2
    sleep 15
    continue
  fi
  python - "$tmp" <<'PY' && exit 0
import json, sys
body = json.load(open(sys.argv[1]))
safe = {k: body.get(k) for k in ("state_before", "state", "percent_complete", "elapsed_s")}
print("readiness_index:", json.dumps(safe))
sys.exit(0 if body.get("index_ready") else 1)
PY
  sleep 5
done
msg="readiness_index not complete within ${budget}s; it resumes next release."
if [[ "${GITHUB_ACTIONS:-}" == "true" ]]; then echo "::warning::${msg}" >&2; else echo "##vso[task.logissue type=warning]${msg}" >&2; fi
exit 0
