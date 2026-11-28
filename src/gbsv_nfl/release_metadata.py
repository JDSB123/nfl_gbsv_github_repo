"""Verify release identity against the immutable files bundled with the app.

The manifest is created by CI, travels inside the deployed ZIP, and is checked
against its contents. Environment variables and deployment tags are not proof of
which runtime files were bundled. Data, caches, and reports are deliberately
outside this manifest. The default runtime check is cached once per worker.
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

MANIFEST_NAME = "release_manifest.json"
MANIFEST_SCHEMA = "nfl-release-v1"
REQUIRED_FILES = (
    "function_app.py",
    "host.json",
    "pyproject.toml",
    "README.md",
    "requirements.txt",
    "uv.lock",
)
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")


def release_files(repo_root: Path) -> tuple[Path, ...]:
    """List runtime inputs only; never collect secrets or mutable data directories."""
    paths = [repo_root / name for name in REQUIRED_FILES]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"release input missing: {path.name}")
    source_dir = repo_root / "src" / "gbsv_nfl"
    if not source_dir.is_dir():
        raise ValueError("release input missing: src/gbsv_nfl")
    for directory in (source_dir, repo_root / "config"):
        if directory.is_dir():
            paths.extend(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in {".pyc", ".pyo"}
            )
    if any(path.is_symlink() for path in paths):
        raise ValueError("release inputs must not be symbolic links")
    return tuple(sorted(paths, key=lambda path: path.relative_to(repo_root).as_posix()))


def _tree_digest(files: dict[str, str]) -> str:
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_release_manifest(repo_root: Path, source_revision: str) -> dict[str, Any]:
    """Bind the pipeline's exact source revision to the packaged runtime files."""
    if not _REVISION.fullmatch(source_revision):
        raise ValueError("source_revision must be the full 40-character Git commit SHA")
    files = {
        path.relative_to(repo_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in release_files(repo_root)
    }
    return {
        "schema_version": MANIFEST_SCHEMA,
        "source_revision": source_revision,
        "requirements_sha256": files["requirements.txt"],
        "uv_lock_sha256": files["uv.lock"],
        "source_tree_sha256": _tree_digest(files),
        "files": files,
    }


def verify_release_manifest(
    manifest: Any,
    actual_files: dict[str, str],
    *,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Return public metadata only after every bundled runtime input matches."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError("release manifest schema is missing or unsupported")
    revision = manifest.get("source_revision")
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise ValueError("release manifest source revision is invalid")
    if expected_revision is not None and revision != expected_revision:
        raise ValueError("release manifest does not match the expected source revision")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("release manifest file hashes are missing")
    if any(
        not isinstance(name, str) or not isinstance(digest, str) or not _HASH.fullmatch(digest)
        for name, digest in files.items()
    ):
        raise ValueError("release manifest file hashes are invalid")
    if any(name not in files for name in REQUIRED_FILES):
        raise ValueError("release manifest omits required runtime inputs")
    if not any(name.startswith("src/gbsv_nfl/") for name in files):
        raise ValueError("release manifest omits application source")
    if files != actual_files:
        raise ValueError("bundled runtime files do not match the release manifest")
    expected_hashes = {
        "requirements_sha256": files["requirements.txt"],
        "uv_lock_sha256": files["uv.lock"],
        "source_tree_sha256": _tree_digest(files),
    }
    if any(manifest.get(name) != digest for name, digest in expected_hashes.items()):
        raise ValueError("release manifest summary hashes are inconsistent")
    return {
        "status": "VERIFIED",
        "schema_version": MANIFEST_SCHEMA,
        "source_revision": revision,
        **expected_hashes,
    }


def _load_release_metadata(repo_root: Path) -> dict[str, Any]:
    manifest_path = repo_root / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"status": "UNAVAILABLE", "reason": "release manifest not bundled"}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual = {
            path.relative_to(repo_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in release_files(repo_root)
        }
        return verify_release_manifest(manifest, actual)
    except (OSError, ValueError) as error:
        # Do not echo arbitrary manifest content or file contents through health.
        return {"status": "INVALID", "reason": type(error).__name__}


@lru_cache(maxsize=1)
def _runtime_release_metadata() -> dict[str, Any]:
    return _load_release_metadata(Path(__file__).resolve().parents[2])


def load_release_metadata(repo_root: Path | None = None) -> dict[str, Any]:
    """Load verified metadata; an explicit root is uncached for packaging/tests."""
    metadata = (
        _runtime_release_metadata() if repo_root is None else _load_release_metadata(repo_root)
    )
    return dict(metadata)
