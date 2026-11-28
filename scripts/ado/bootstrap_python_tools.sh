#!/usr/bin/env bash
# Bootstrap through the wheel/hash published by the Python security team.
set -euo pipefail

uv_version="${1:-0.13.4}"
if [[ "$#" -gt 1 || "$uv_version" != "0.13.4" ]]; then
  echo "Refusing an unreviewed uv version; this release requires 0.13.4." >&2
  exit 2
fi

# Old pip may trust the compromised CA. The externally verified SHA-256
# authenticates this exact wheel before installation; no dependency lookup.
pip_wheel="https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl"
pip_sha256="fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
python -m pip install --disable-pip-version-check --no-deps \
  "pip @ ${pip_wheel}#sha256=${pip_sha256}"

# Use the repaired pip trust store for subsequent package resolution.
python -m pip install --disable-pip-version-check --upgrade \
  "certifi==2026.10.19" "uv==${uv_version}"
