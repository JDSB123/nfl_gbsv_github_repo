"""nflverse weekly rosters: point-in-time team membership for the roster-departure feature.

``roster_weekly_{season}.csv`` has one row per player per team per week. Only team membership
is used (who is still with the club for that week); game-day statuses such as ``INA`` are not
read, so the week-``w`` snapshot carries no in-game information. Research/backtest input for
the departure feature (docs/audits/RESIDUAL_REFIT_2026-11-19.md); not fetched live.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

WEEKLY_ROSTERS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "weekly_rosters/roster_weekly_{season}.csv"
)
# Statuses that mean the player is no longer with the club that week.
OFF_TEAM_STATUSES = frozenset({"CUT", "RET", "TRD", "TRC", "TRT"})
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}


@dataclass(frozen=True, slots=True)
class RosterRow:
    season: int
    week: int
    team: str
    status: str
    full_name: str
    pfr_id: str | None = None


def parse_weekly_roster_csv(payload: bytes) -> tuple[RosterRow, ...]:
    reader = csv.DictReader(
        io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", errors="replace", newline="")
    )
    missing = {"season", "week", "team", "status", "full_name"} - set(reader.fieldnames or ())
    if missing:
        raise ValueError(f"nflverse weekly roster schema missing columns: {sorted(missing)}")
    rows: list[RosterRow] = []
    for row in reader:
        try:
            season, week = int(row["season"]), int(row["week"])
        except (TypeError, ValueError):
            continue
        team = (row.get("team") or "").strip()
        name = (row.get("full_name") or "").strip()
        if not team or not name:
            continue
        rows.append(
            RosterRow(
                season,
                week,
                _ALIASES.get(team, team),
                (row.get("status") or "").strip().upper(),
                name,
                (row.get("pfr_id") or "").strip() or None,
            )
        )
    return tuple(rows)
