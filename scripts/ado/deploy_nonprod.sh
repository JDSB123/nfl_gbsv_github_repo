#!/usr/bin/env bash
# Compatibility entry point for existing operator commands. This target is production.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "deploy_nonprod.sh is deprecated: deploying to the live NFL production stack." >&2
exec bash "$script_dir/deploy_production.sh" "$@"
