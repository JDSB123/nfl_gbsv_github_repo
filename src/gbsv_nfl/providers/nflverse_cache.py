"""Download the public nflverse inputs the point-in-time replay and the refit fitters read.

Moved from ``scripts/fit/fetch_nflverse_cache.py`` (now a thin CLI over this module) so the
scheduled refit job can use it. Cache layout (``pit_replay`` / ``refit_common`` expect it)::

    games.csv, pbp_<yr>.csv.gz, snap_counts_<yr>.csv, injuries_<yr>.csv,
    qbr_week_level.csv.gz, ngs_passing.csv.gz, manifest.json

``manifest.json`` records the source URL, byte size and sha256 of every file, so a refit records
exactly which data it used (the upstream files are mutable; the digests make drift visible).
Only public nflverse release assets are fetched; no credentials.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

REL = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
USER_AGENT = "gbsv-nfl-fit/1"


def targets(first: int, last: int, *, pbp_only: bool = False) -> dict[str, str]:
    out = {
        "games.csv": GAMES,
        "qbr_week_level.csv.gz": f"{REL}/espn_data/qbr_week_level.csv.gz",
        "ngs_passing.csv.gz": f"{REL}/nextgen_stats/ngs_passing.csv.gz",
    }
    for yr in range(first, last + 1):
        out[f"pbp_{yr}.csv.gz"] = f"{REL}/pbp/play_by_play_{yr}.csv.gz"
        out[f"snap_counts_{yr}.csv"] = f"{REL}/snap_counts/snap_counts_{yr}.csv"
        out[f"injuries_{yr}.csv"] = f"{REL}/injuries/injuries_{yr}.csv"
    if pbp_only:
        out = {k: v for k, v in out.items() if k.startswith("pbp_")}
    return out


def fetch(
    url: str, dest: Path, attempts: int = 4, sleep: Callable[[float], None] = time.sleep
) -> None:
    """Download to a unique temp name and rename into place (never a partial file)."""
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            os.replace(tmp, dest)
            return
        except Exception as error:  # retry transient network errors
            tmp.unlink(missing_ok=True)
            if i == attempts - 1:
                raise
            print(f"retry {url}: {type(error).__name__}", file=sys.stderr)
            sleep(2 ** (i + 1))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def build_cache(
    out: Path,
    first: int,
    last: int,
    *,
    refresh: bool | Callable[[str], bool] = False,
    pbp_only: bool = False,
    fetcher: Callable[[str, Path], None] = fetch,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fetch every missing (or ``refresh``-selected) file and write ``manifest.json``."""
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    for name, url in targets(first, last, pbp_only=pbp_only).items():
        dest = out / name
        again = refresh(name) if callable(refresh) else refresh
        if again or not dest.is_file():
            if log is not None:
                log(f"fetch {name}")
            fetcher(url, dest)
        manifest[name] = {"url": url, "bytes": dest.stat().st_size, "sha256": sha256(dest)}
    target = out / "manifest.json"
    tmp = target.with_name(f".manifest.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, target)
    return manifest
