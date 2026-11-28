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


def _git_ls_files(*args: str) -> list[str]:
    return subprocess.run(
        ["git", "ls-files", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def main() -> int:
    findings: list[tuple[str, str]] = []
    tracked = set(_git_ls_files("-c"))
    git_files = sorted(tracked | set(_git_ls_files("-o", "--exclude-standard")))
    for relative_path in git_files:
        path = ROOT / relative_path
        if not path.is_file():
            continue
        # Local-only exclusions apply to untracked files only: a tracked (committed or
        # force-added) file is always scanned, wherever it lives and whatever its name.
        if relative_path not in tracked and (
            EXCLUDED_PARTS.intersection(path.parts) or path.name in EXCLUDED_NAMES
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
