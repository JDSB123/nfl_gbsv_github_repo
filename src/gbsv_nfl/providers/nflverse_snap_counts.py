"""nflverse snap counts and pre-game availability features (injury impact, snap continuity).

Stats only, no market data. Features match the research definitions used to fit
``STACK_MARGIN_AVAIL`` in ``gbsv_nfl.models.stats_ensemble``:

* ``injury_impact``: sum over this week's Out/Doubtful/Questionable players of
  status weight x position weight x trailing 6-week average snap share.
* ``continuity``: share of the trailing 6-week snap-share mass still present in the
  team's most recent game (1.0 means an unchanged lineup).
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

PROVIDER = "nflverse_snap_counts"
SNAP_COUNTS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "snap_counts/snap_counts_{season}.csv"
)
LOOKBACK_WEEKS = 6
POSITION_WEIGHTS = {
    "QB": 0.0, "T": 0.6, "G": 0.6, "C": 0.6, "OL": 0.6, "OT": 0.6, "OG": 0.6,
    "WR": 0.5, "TE": 0.3, "RB": 0.3, "FB": 0.1, "DE": 0.4, "DT": 0.4, "NT": 0.4,
    "DL": 0.4, "LB": 0.3, "ILB": 0.3, "OLB": 0.4, "MLB": 0.3, "CB": 0.6, "DB": 0.5,
    "S": 0.4, "FS": 0.4, "SS": 0.4,
}  # fmt: skip
STATUS_WEIGHTS = {"Out": 1.0, "Doubtful": 0.85, "Questionable": 0.25}
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
_CACHE: dict[int, tuple[datetime, tuple[SnapShareRow, ...]]] = {}
_CURRENT_TTL_SECONDS = 6 * 3600


@dataclass(frozen=True, slots=True)
class SnapShareRow:
    season: int
    week: int
    team: str
    player_key: str
    position: str
    share: float


def player_key(name: str | None) -> str:
    return re.sub(r"[^a-z]", "", (name or "").lower())


def _team(value: str | None) -> str:
    value = (value or "").strip()
    return _ALIASES.get(value, value)


def _pct(value: str | None) -> float:
    if value is None or value in ("", "NA"):
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def parse_snap_counts_csv(payload: bytes) -> tuple[SnapShareRow, ...]:
    reader = csv.DictReader(
        io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", errors="replace", newline="")
    )
    rows: list[SnapShareRow] = []
    for row in reader:
        try:
            season, week = int(row["season"]), int(row["week"])
        except (KeyError, TypeError, ValueError):
            continue
        team, key = _team(row.get("team")), player_key(row.get("player"))
        if not team or not key:
            continue
        share = max(_pct(row.get("offense_pct")), _pct(row.get("defense_pct")))
        rows.append(
            SnapShareRow(season, week, team, key, (row.get("position") or "").strip(), share)
        )
    return tuple(rows)


def team_availability(
    snaps: Iterable[SnapShareRow],
    injuries: Iterable[Any],
    *,
    team: str,
    season: int,
    week: int,
) -> tuple[float, float]:
    """Return ``(injury_impact, continuity)`` for ``team`` before (season, week).

    ``injuries`` are rows with ``season``, ``week``, ``full_name``, ``report_status`` and a
    team attribute (``team_id`` or ``team``). Defaults to ``(0.0, 1.0)`` without history.
    """
    team = _team(team)
    snap_list = list(snaps)
    weeks = sorted({(r.season, r.week) for r in snap_list if (r.season, r.week) < (season, week)})
    window = set(weeks[-LOOKBACK_WEEKS:])
    past = [r for r in snap_list if r.team == team and (r.season, r.week) in window]
    if not past:
        return 0.0, 1.0
    last_key = max((r.season, r.week) for r in past)
    totals: dict[str, list[float]] = {}
    positions: dict[str, str] = {}
    games: dict[str, int] = {}
    last: dict[str, float] = {}
    for r in past:
        acc = totals.setdefault(r.player_key, [0.0])
        acc[0] += r.share
        games[r.player_key] = games.get(r.player_key, 0) + 1
        positions.setdefault(r.player_key, r.position)
        if (r.season, r.week) == last_key:
            last[r.player_key] = r.share
    avg = {k: v[0] / games[k] for k, v in totals.items()}
    mass = sum(avg.values())
    continuity = sum(min(v, last.get(k, 0.0)) for k, v in avg.items()) / max(mass, 1e-9)
    impact = 0.0
    seen: set[str] = set()
    for inj in injuries:
        inj_team = _team(str(getattr(inj, "team_id", None) or getattr(inj, "team", "")))
        if inj_team != team or inj.season != season or inj.week != week:
            continue
        weight = STATUS_WEIGHTS.get(str(inj.report_status))
        key = player_key(getattr(inj, "full_name", None))
        if weight is None or key not in avg or key in seen:
            continue
        seen.add(key)
        impact += weight * POSITION_WEIGHTS.get(positions[key], 0.3) * avg[key]
    return impact, continuity


def snap_counts_retrieved_at(season: int) -> datetime | None:
    """Retrieval timestamp of the current process's snap-count cache."""
    hit = _CACHE.get(season)
    return None if hit is None else hit[0]


class NflverseSnapCounts:
    def __init__(self, raw_store: RawObjectStore, *, client: httpx.Client | None = None) -> None:
        self._raw_store = raw_store
        self._client = client or create_resilient_instrumented_client(
            timeout=60.0,
            max_retries=3,
            follow_redirects=True,
            headers={"User-Agent": "gbsv-nfl-snap-counts/0.1"},
        )

    def fetch(self, season: int) -> tuple[SnapShareRow, ...]:
        now = datetime.now(UTC)
        cached = _CACHE.get(season)
        if cached is not None and (now - cached[0]).total_seconds() < _CURRENT_TTL_SECONDS:
            return cached[1]
        response = self._client.get(SNAP_COUNTS_URL.format(season=season))
        response.raise_for_status()
        self._raw_store.persist_bytes(PROVIDER, response.content, now, suffix=".csv")
        rows = parse_snap_counts_csv(response.content)
        _CACHE[season] = (now, rows)
        return rows
