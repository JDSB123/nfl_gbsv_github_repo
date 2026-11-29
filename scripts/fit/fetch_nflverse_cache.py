"""Download the public nflverse inputs the joint-model replay and refit read.

Writes the cache layout ``scripts/research/score_gap/backtest_joint.py`` expects
(``NFLVERSE_CACHE`` and ``NFLVERSE_EXTRA`` may point to the same directory):

    games.csv, pbp_<yr>.csv.gz, snap_counts_<yr>.csv, injuries_<yr>.csv,
    qbr_week_level.csv.gz, ngs_passing.csv.gz

plus ``manifest.json`` with the source URL, byte size and sha256 of every file, so a
refit records exactly which data it used. Existing files are kept (pass --refresh to
re-download). The logic lives in ``gbsv_nfl.providers.nflverse_cache`` (shared with the
scheduled refit job). Only public nflverse release assets are fetched; no credentials.

Run:
    uv run python scripts/fit/fetch_nflverse_cache.py --out .cache/nflverse --first 2014 --last 2025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gbsv_nfl.providers.nflverse_cache import build_cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(".cache/nflverse"))
    ap.add_argument("--first", type=int, default=2014)
    ap.add_argument("--last", type=int, default=2025)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--pbp-only", action="store_true", help="only the pbp_<yr> files")
    args = ap.parse_args()
    manifest = build_cache(
        args.out,
        args.first,
        args.last,
        refresh=args.refresh,
        pbp_only=args.pbp_only,
        log=lambda msg: print(msg, flush=True),
    )
    print(f"{len(manifest)} files in {args.out}")


if __name__ == "__main__":
    main()
