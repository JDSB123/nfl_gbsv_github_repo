"""Offline command-contract tests; no dependency downloads or live changes."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ado/bootstrap_python_tools.sh"
PIP_SHA256 = "fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"


def invoke(
    tmp_path: Path, args: tuple[str, ...] = (), *, fail: bool = False
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Replace Python with an isolated shell fixture that only records arguments."""
    executable = tmp_path / "python"
    log = tmp_path / "calls.txt"
    executable.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" >> "$BOOTSTRAP_TEST_LOG"\n'
        + ("exit 17\n" if fail else "exit 0\n")
    )
    executable.chmod(0o700)
    env = {**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin", "BOOTSTRAP_TEST_LOG": str(log)}
    result = subprocess.run(
        ["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, check=False
    )
    return result, log.read_text().splitlines() if log.exists() else []


@pytest.mark.parametrize("args", [(), ("0.13.4",)])
def test_hashed_pip_precedes_dependency_resolution(tmp_path: Path, args: tuple[str, ...]) -> None:
    result, calls = invoke(tmp_path, args)
    assert result.returncode == 0
    assert len(calls) == 2
    assert "--no-deps pip @ https://files.pythonhosted.org/" in calls[0]
    assert calls[0].endswith("pip-26.2.2-py3-none-any.whl#sha256=" + PIP_SHA256)
    assert "certifi==2026.10.19 uv==0.13.4" in calls[1]
    assert all("--trusted-host" not in call and "--insecure" not in call for call in calls)


@pytest.mark.parametrize("args", [("0.11.24",), ("0.13.4; echo unsafe",), ("0.13.4", "extra")])
def test_unreviewed_versions_fail_before_network(tmp_path: Path, args: tuple[str, ...]) -> None:
    result, calls = invoke(tmp_path, args)
    assert result.returncode == 2
    assert not calls


def test_pip_failure_does_not_fall_back(tmp_path: Path) -> None:
    result, calls = invoke(tmp_path, fail=True)
    assert result.returncode == 17
    assert len(calls) == 1
