# ruff: noqa: SIM115
# Research-only reproduction script for docs/audits/STATS_IMPROVEMENT_2026-10-21.md.
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from azure.identity import AzureCliCredential
from azure.storage.blob import ContainerClient

from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.tracking.stats_accuracy import update_tracker

cc = ContainerClient(
    "https://azstw4mvyt43ca5us.blob.core.windows.net",
    "gbsv-nfl-data",
    credential=AzureCliCredential(),
)
s = NflverseSchedules(RawObjectStore(Path("/tmp/wxd"))).fetch(2026)
finals = [
    {
        "game_id": r.game.game_id,
        "week": r.game.week,
        "kickoff_utc": r.game.scheduled_start_utc,
        "home_score": r.home_score,
        "away_score": r.away_score,
    }
    for r in s.records
    if r.home_score is not None
]
local = {}


def dl(n):
    if n in local:
        return local[n]
    try:
        return cc.download_blob(n).readall()
    except Exception:
        return None


out = update_tracker(
    season=2026,
    finals=finals,
    list_names=lambda p: [
        n for n in cc.list_blob_names(name_starts_with=p) if n.endswith("board.json")
    ],
    download=dl,
    upload=local.__setitem__,
)
print(out)
summ = json.loads(local["tracking/stats_accuracy/season=2026/summary.json"])
json.dump(summ, open("/workspace/stats1021/live_tracker_summary.json", "w"), indent=1)
print(json.dumps(summ["overall"], indent=1))
print(
    {
        w: (
            v["games"],
            v.get("winner_pct"),
            v.get("margin_mae"),
            v.get("total_mae"),
            v.get("brier"),
        )
        for w, v in summ["by_week"].items()
    }
)
