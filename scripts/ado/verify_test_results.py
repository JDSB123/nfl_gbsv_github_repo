"""Require an executed, fully passing hosted-CI test suite, including card contracts."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

CONTRACT_MODULE = "tests.contracts.test_nfl_dashboard_contract"


def validate_test_results(path: Path) -> dict[str, int | str]:
    """Count actual JUnit cases; skipped/xfail cases must never satisfy the CI gate."""
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    if not cases:
        raise ValueError("JUnit report contains no executed test cases")
    skipped = sum(case.find("skipped") is not None for case in cases)
    failures = sum(case.find("failure") is not None for case in cases)
    errors = sum(case.find("error") is not None for case in cases)
    if skipped or failures or errors:
        raise ValueError(
            f"JUnit report is not fully passing: {skipped} skipped, "
            f"{failures} failed, {errors} errors"
        )
    contract_cases = sum(
        case.get("classname", "") == CONTRACT_MODULE
        or case.get("classname", "").startswith(f"{CONTRACT_MODULE}.")
        for case in cases
    )
    if not contract_cases:
        raise ValueError("Dashboard contract tests were not executed")
    return {
        "status": "PASSED",
        "test_cases": len(cases),
        "passed": len(cases),
        "skipped": skipped,
        "failures": failures,
        "errors": errors,
        "dashboard_contract_cases": contract_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("junit", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = validate_test_results(args.junit)
    except (OSError, ET.ParseError, ValueError) as error:
        result = {"status": "FAILED", "reason": str(error)}
    encoded = json.dumps(result, sort_keys=True)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
