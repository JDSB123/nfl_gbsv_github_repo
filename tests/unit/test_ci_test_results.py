"""Test-only JUnit fixtures for the hosted-CI execution gate."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ado.verify_test_results import CONTRACT_MODULE, validate_test_results


def _report(tmp_path: Path, cases: str) -> Path:
    path = tmp_path / "junit.xml"
    path.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>", encoding="utf-8")
    return path


def test_ci_accepts_executed_contracts_and_counts_cases_not_summary_attributes(
    tmp_path: Path,
) -> None:
    report = _report(
        tmp_path,
        f'<testcase classname="{CONTRACT_MODULE}" name="contract"/>'
        '<testcase classname="tests.unit.example" name="unit"/>',
    )
    result = validate_test_results(report)
    assert result["passed"] == 2
    assert result["dashboard_contract_cases"] == 1
    assert result["skipped"] == 0


@pytest.mark.parametrize("outcome", ["skipped", "failure", "error"])
def test_ci_rejects_nonpassing_cases_including_pytest_xfail(
    tmp_path: Path, outcome: str
) -> None:
    report = _report(
        tmp_path,
        f'<testcase classname="{CONTRACT_MODULE}" name="contract"/>'
        f'<testcase classname="tests.unit.example" name="unit"><{outcome}/></testcase>',
    )
    with pytest.raises(ValueError, match="not fully passing"):
        validate_test_results(report)


def test_ci_rejects_empty_suite_even_if_summary_claims_passing_tests(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    report.write_text('<testsuites><testsuite tests="100"/></testsuites>', encoding="utf-8")
    with pytest.raises(ValueError, match="no executed test cases"):
        validate_test_results(report)


def test_ci_rejects_report_without_dashboard_contracts(tmp_path: Path) -> None:
    report = _report(tmp_path, '<testcase classname="tests.unit.example" name="unit"/>')
    with pytest.raises(ValueError, match="Dashboard contract tests were not executed"):
        validate_test_results(report)


@pytest.mark.parametrize("contents", [None, "not XML", ""])
def test_ci_cli_fails_closed_for_missing_or_invalid_report(
    tmp_path: Path, contents: str | None
) -> None:
    report = tmp_path / "junit.xml"
    if contents is not None:
        report.write_text(contents, encoding="utf-8")
    command = Path(__file__).resolve().parents[2] / "scripts/ado/verify_test_results.py"
    result = subprocess.run(
        [sys.executable, str(command), str(report)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert '"status": "FAILED"' in result.stdout
