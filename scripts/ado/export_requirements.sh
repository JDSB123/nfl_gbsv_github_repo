#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
cd "$repo_root"

if [[ "${1:-}" != "" && "${1:-}" != "--check" ]]; then
  echo "Usage: bash scripts/ado/export_requirements.sh [--check]" >&2
  exit 2
fi

temporary="$(mktemp)"
trap 'rm -f "$temporary"' EXIT
# Export the existing lock graph, including transitive pins and archive hashes.
# Exclude the local package: Functions loads our bundled src/ via PYTHONPATH.
uv export --frozen --no-dev --no-emit-project --no-header --no-annotate \
  --format requirements.txt --output-file "$temporary" >/dev/null

if [[ "${1:-}" == "--check" ]]; then
  if ! cmp -s requirements.txt "$temporary"; then
    echo "requirements.txt differs from uv.lock. Run bash scripts/ado/export_requirements.sh." >&2
    exit 1
  fi
  echo "Runtime requirements match the frozen lock export."
else
  cp "$temporary" requirements.txt
  echo "Exported pinned, hashed runtime requirements from uv.lock."
fi
