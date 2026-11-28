"""Validate downloaded endpoint responses without invoking provider capture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gbsv_nfl.deployment_validation import validate_deployment_payloads, validate_release_health


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--health-only", action="store_true")
    parser.add_argument("--max-board-age-seconds", type=int, default=8 * 3600)
    parser.add_argument("--max-quote-age-seconds", type=int, default=8 * 3600)
    args = parser.parse_args()
    try:
        health = _object(args.responses / "health.json")
        expected_release = _object(args.expected_manifest)
        if args.health_only:
            result = validate_release_health(
                health,
                expected_revision=args.expected_revision,
                expected_release=expected_release,
            )
        else:
            result = validate_deployment_payloads(
                health,
                _object(args.responses / "scope.json"),
                _object(args.responses / "predictions.json"),
                _object(args.responses / "api_nfl.json"),
                expected_revision=args.expected_revision,
                expected_release=expected_release,
                max_board_age_seconds=args.max_board_age_seconds,
                max_quote_age_seconds=args.max_quote_age_seconds,
            )
    except (OSError, ValueError) as error:
        raise SystemExit(f"Deployment verification failed: {error}") from error
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
