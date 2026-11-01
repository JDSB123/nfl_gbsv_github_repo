"""Execution-level tests for the NFL CI infrastructure opt-in gate."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ado/deploy_production.sh"


def _gate(skip: str | None, branch: str) -> subprocess.CompletedProcess[str]:
    source = SCRIPT.read_text(encoding="utf-8")
    start = source.index('skip_provision="${AZD_SKIP_PROVISION:-true}"')
    end = source.index('if [[ "$should_provision" == "true" ]]; then', start)
    env = os.environ.copy()
    env["BUILD_SOURCEBRANCH"] = branch
    if skip is None:
        env.pop("AZD_SKIP_PROVISION", None)
    else:
        env["AZD_SKIP_PROVISION"] = skip
    command = "set -euo pipefail\n" + source[start:end] + '\nprintf "%s" "$should_provision"'
    return subprocess.run(
        ["bash", "-c", command],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize("branch", ["refs/heads/main", "refs/heads/feature/ci"])
@pytest.mark.parametrize("skip", [None, "true", "TRUE", "True"])
def test_default_skips_infrastructure(skip: str | None, branch: str) -> None:
    result = _gate(skip, branch)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "false"


@pytest.mark.parametrize("branch", ["refs/heads/main", "refs/heads/feature/ci"])
@pytest.mark.parametrize("skip", ["false", "FALSE", "False"])
def test_only_explicit_opt_in_provisions(skip: str, branch: str) -> None:
    result = _gate(skip, branch)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "true"


def test_invalid_flag_exits_instead_of_provisioning() -> None:
    result = _gate("invalid", "refs/heads/main")
    assert result.returncode == 2
    assert "AZD_SKIP_PROVISION must be true or false" in result.stderr
