"""Download the public nflverse inputs the joint-model replay and refit read.

Writes the cache layout ``scripts/research/score_gap/backtest_joint.py`` expects
(``NFLVERSE_CACHE`` and ``NFLVERSE_EXTRA`` may point to the same directory):

    games.csv, pbp_<yr>.csv.gz, snap_counts_<yr>.csv, injuries_<yr>.csv,
    qbr_week_level.csv.gz, ngs_passing.csv.gz

plus ``manifest.json`` with the source URL, byte size and sha256 of every file, so a
refit records exactly which data it used. Existing files are kept (pass --refresh to
re-download). Only public nflverse release assets are fetched; no credentials.

Run:
    uv run python scripts/fit/fetch_nflverse_cache.py --out .cache/nflverse --first 2014 --last 2025
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REL = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"


def targets(first: int, last: int) -> dict[str, str]:
    out = {
        "games.csv": GAMES,
        "qbr_week_level.csv.gz": f"{REL}/espn_data/qbr_week_level.csv.gz",
        "ngs_passing.csv.gz": f"{REL}/nextgen_stats/ngs_passing.csv.gz",
    }
    for yr in range(first, last + 1):
        out[f"pbp_{yr}.csv.gz"] = f"{REL}/pbp/play_by_play_{yr}.csv.gz"
        out[f"snap_counts_{yr}.csv"] = f"{REL}/snap_counts/snap_counts_{yr}.csv"
        out[f"injuries_{yr}.csv"] = f"{REL}/injuries/injuries_{yr}.csv"
    return out


def fetch(url: str, dest: Path, attempts: int = 4) -> None:
    # Unique temp name per process, renamed into place only when complete, so concurrent runs
    # sharing a cache never read or clobber each other's partial downloads.
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "gbsv-nfl-fit/1"})
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            os.replace(tmp, dest)
            return
        except Exception as error:  # retry transient network errors
            tmp.unlink(missing_ok=True)
            if i == attempts - 1:
                raise
            print(f"retry {url}: {error}", file=sys.stderr)
            time.sleep(2 ** (i + 1))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(".cache/nflverse"))
    ap.add_argument("--first", type=int, default=2014)
    ap.add_argument("--last", type=int, default=2025)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--pbp-only", action="store_true", help="only the pbp_<yr> files")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    wanted = targets(args.first, args.last)
    if args.pbp_only:
        wanted = {k: v for k, v in wanted.items() if k.startswith("pbp_")}
    for name, url in wanted.items():
        dest = args.out / name
        if args.refresh or not dest.is_file():
            print("fetch", name, flush=True)
            fetch(url, dest)
        manifest[name] = {"url": url, "bytes": dest.stat().st_size, "sha256": sha256(dest)}
    out = args.out / "manifest.json"
    tmp = out.with_name(f".manifest.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, out)
    print(f"{len(manifest)} files in {args.out}")


if __name__ == "__main__":
    main()
