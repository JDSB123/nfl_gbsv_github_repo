"""Conservative repository scan that never prints matched secret content."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {
    ".azure",
    ".azurite",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".tools",
    ".venv",
    "__pycache__",
    "data",
    "node_modules",
}
EXCLUDED_NAMES = {
    ".env",
    "GBSV_NFL_AGENT_BOOTSTRAP.zip",
    "configs_apis_jb.txt",
    "uv.lock",
}
PATTERNS = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "azure_connection_string": re.compile(r"DefaultEndpointsProtocol=https?;.*AccountKey=", re.I),
    "assigned_secret": re.compile(
        r"(?i)(?:api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-+/=]{16,}"
    ),
}


def main() -> int:
    findings: list[tuple[str, str]] = []
    git_files = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    for relative_path in git_files:
        path = ROOT / relative_path
        if (
            not path.is_file()
            or EXCLUDED_PARTS.intersection(path.parts)
            or path.name in EXCLUDED_NAMES
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for rule, pattern in PATTERNS.items():
            if pattern.search(text):
                findings.append((relative_path, rule))
    print(f"secret_scan_findings={len(findings)}")
    for relative_path, rule in findings:
        print(f"path={relative_path} rule={rule}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
