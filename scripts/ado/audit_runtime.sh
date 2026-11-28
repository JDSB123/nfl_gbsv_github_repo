#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
report="${1:?Usage: bash scripts/ado/audit_runtime.sh <report.json>}"
mkdir -p "$(dirname "$report")"

# This is the exact hashed lock export included in the deployment package.
# Neither vulnerabilities nor collection/service errors may become a green gate.
if pip-audit --strict --require-hashes --disable-pip \
  --requirement "$repo_root/requirements.txt" --desc --format json --output "$report"; then
  exit 0
else
  audit_status=$?
fi

# The JSON report is already preserved as a validation artifact. Report only
# package/version/advisory/fix identifiers in the job log, not dependency
# installation URLs, credentials, or arbitrary untrusted descriptions.
if [[ -s "$report" ]]; then
  python3 - "$report" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as f:
        dependencies = json.load(f).get("dependencies", [])
except (OSError, ValueError, TypeError) as exc:
    print(f"Audit report unavailable: {type(exc).__name__}")
else:
    for dependency in dependencies:
        vulns = dependency.get("vulns") or []
        if not vulns:
            continue
        name = str(dependency.get("name", "unknown"))
        version = str(dependency.get("version", "unknown"))
        for vulnerability in vulns:
            vid = str(vulnerability.get("id", "unknown"))
            fixed = ",".join(map(str, vulnerability.get("fix_versions") or [])) or "none"
            print(f"AUDIT_FINDING package={name} version={version} id={vid} fixes={fixed}")
PY
fi
exit "$audit_status"
