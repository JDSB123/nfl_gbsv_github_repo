"""Build or verify the exact source package passed from validation to deployment."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gbsv_nfl.release_metadata import (
    MANIFEST_NAME,
    build_release_manifest,
    release_files,
    verify_release_manifest,
)


def _write_runtime_file(archive: ZipFile, name: str, contents: bytes | str) -> None:
    # Deployment extracts as a different owner from the Functions worker. In
    # particular, writestr(name, ...) defaults to an unreadable Unix mode 0600.
    info = ZipInfo(name)
    info.create_system = 3  # Unix permissions, independent of the build host.
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    archive.writestr(info, contents, compress_type=ZIP_DEFLATED)


def build_package(source_root: Path, output: Path, revision: str) -> dict[str, Any]:
    source_root = source_root.resolve()
    manifest = build_release_manifest(source_root, revision)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in release_files(source_root):
                _write_runtime_file(
                    archive, path.relative_to(source_root).as_posix(), path.read_bytes()
                )
            _write_runtime_file(archive, MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
        metadata = verify_package(temporary, revision)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def verify_package(package: Path, expected_revision: str) -> dict[str, Any]:
    with ZipFile(package) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("release package contains duplicate paths")
        if any(name.startswith("/") or ".." in Path(name).parts or "\\" in name for name in names):
            raise ValueError("release package contains unsafe paths")
        if any(
            info.create_system != 3 or info.external_attr >> 16 != stat.S_IFREG | 0o644
            for info in archive.infolist()
        ):
            raise ValueError("release package entries must be regular files with Unix mode 0644")
        manifest = json.loads(archive.read(MANIFEST_NAME))
        actual = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in names
            if name != MANIFEST_NAME and not name.endswith("/")
        }
    return verify_release_manifest(manifest, actual, expected_revision=expected_revision)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--source-root", type=Path, default=Path.cwd())
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--revision", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--package", type=Path, required=True)
    verify.add_argument("--expected-revision", required=True)
    args = parser.parse_args()
    if args.command == "build":
        metadata = build_package(args.source_root, args.output, args.revision)
    else:
        metadata = verify_package(args.package, args.expected_revision)
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
