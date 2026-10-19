#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
report="${1:?Usage: bash scripts/ado/audit_runtime.sh <report.json>}"
mkdir -p "$(dirname "$report")"

# This is the exact hashed lock export included in the deployment package.
# Neither vulnerabilities nor collection/service errors may become a green gate.
pip-audit --strict --require-hashes --disable-pip \
  --requirement "$repo_root/requirements.txt" --desc --format json --output "$report"
