"""Dated, immutable all-team roster snapshots for point-in-time roster features.

nflverse ``roster_weekly`` rows for completed weeks are revised through game day (they
carry game-day ``INA`` statuses and late reserve-list moves), so a backtest built on them
sees later information than a live prediction would. This module captures what the free
sources say *right now* and stores it once, keyed by capture time, so roster features can
later be trained and served on identical as-of data:

* nflverse weekly rosters (latest week in the current-season file),
* ESPN team rosters for all 32 clubs (athlete status and injury designations),
* the ESPN league injury report (every status, IR included).

Blob layout: ``rosters/snapshots/YYYY-MM-DD/HHMMSSZ.json`` (UTC capture time). A snapshot
is written with a create-only upload and is never overwritten or modified. A capture is
all-or-nothing: if any source fails or comes back incomplete, nothing is written and the
skip is logged. Research/data only: no model reads these snapshots yet.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

from gbsv_nfl.canonical.clock import ensure_utc, parse_utc
from gbsv_nfl.canonical.teams import NFL_TEAMS

logger = logging.getLogger(__name__)

SCHEMA = "roster_snapshot_v1"
BLOB_PREFIX = "rosters/snapshots"
NFLVERSE_WEEKLY_ROSTERS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "weekly_rosters/roster_weekly_{season}.csv"
)
ESPN_TEAM_ROSTER_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team}/roster"
)
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
TEAM_IDS: tuple[str, ...] = tuple(t.team_id for t in NFL_TEAMS)
# Pre-kickoff capture: the hourly run whose clock is 30-90 min before a kickoff.
PREKICK_EARLY = timedelta(minutes=30)
PREKICK_LATE = timedelta(minutes=90)
_ESPN_PATH_ABBR = {"WAS": "wsh", "LAR": "lar"}
_ESPN_TO_CANON = {"WSH": "WAS", "LA": "LAR", "JAC": "JAX"}
_NFLVERSE_TO_CANON = {"LA": "LAR", "STL": "LAR", "SD": "LAC", "OAK": "LV"}
_NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})/(\d{6})Z\.json$")
_NFLVERSE_FIELDS = (
    "season", "week", "team", "status", "status_description_abbr", "full_name",
    "position", "gsis_id", "espn_id", "pfr_id",
)  # fmt: skip


class SourceUnavailable(RuntimeError):
    """A source failed or returned an incomplete payload; the capture must be skipped."""


class _Container(Protocol):
    def download_blob(self, name: str) -> bytes | None: ...

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None: ...


Getter = Callable[[str], bytes]
Lister = Callable[[str], Iterable[str]]


def snapshot_blob_name(captured_at_utc: datetime) -> str:
    ts = ensure_utc(captured_at_utc, "captured_at_utc")
    return f"{BLOB_PREFIX}/{ts:%Y-%m-%d}/{ts:%H%M%S}Z.json"


def parse_snapshot_time(name: str) -> datetime | None:
    """Capture time encoded in a snapshot blob name, or ``None`` for foreign names."""
    if not name.startswith(BLOB_PREFIX + "/"):
        return None
    match = _NAME_RE.match(name[len(BLOB_PREFIX) + 1 :])
    if match is None:
        return None
    return datetime.strptime(f"{match[1]} {match[2]}", "%Y-%m-%d %H%M%S").replace(tzinfo=UTC)


# ---------------------------------------------------------------------------- parsers


def parse_nflverse_latest_week(payload: bytes, *, season: int) -> dict[str, Any]:
    """Each team's latest-week rows from nflverse's current-season weekly roster file."""
    reader = csv.DictReader(
        io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", errors="replace", newline="")
    )
    missing = {"season", "week", "team", "status", "full_name"} - set(reader.fieldnames or ())
    if missing:
        raise SourceUnavailable(f"nflverse weekly rosters missing columns {sorted(missing)}")
    by_week: dict[int, list[dict[str, Any]]] = {}
    for row in reader:
        try:
            if int(row["season"]) != season:
                continue
            week = int(row["week"])
        except (TypeError, ValueError):
            continue
        team = (row.get("team") or "").strip()
        rec: dict[str, Any] = {f: (row.get(f) or "").strip() or None for f in _NFLVERSE_FIELDS}
        rec["season"], rec["week"] = season, week
        rec["team"] = _NFLVERSE_TO_CANON.get(team, team)
        by_week.setdefault(week, []).append(rec)
    if not by_week:
        raise SourceUnavailable(f"nflverse weekly rosters have no {season} rows")
    # Bye teams have no rows in a week, so keep each team's own latest week.
    latest: dict[str, int] = {}
    for week, week_rows in by_week.items():
        for r in week_rows:
            latest[r["team"]] = max(latest.get(r["team"], 0), week)
    missing_teams = sorted(set(TEAM_IDS) - set(latest))
    if missing_teams:
        raise SourceUnavailable(f"nflverse weekly rosters missing teams {missing_teams}")
    rows = [r for wk, wk_rows in by_week.items() for r in wk_rows if latest[r["team"]] == wk]
    return {"season": season, "week": max(by_week), "team_weeks": latest, "rows": rows}


def parse_espn_team_roster(payload: bytes) -> list[dict[str, Any]]:
    doc = json.loads(payload)
    out: list[dict[str, Any]] = []
    for group in doc.get("athletes", []) or []:
        if not isinstance(group, dict):
            continue
        for athlete in group.get("items") or []:
            status = athlete.get("status")
            injuries = [
                {"status": inj.get("status"), "date": inj.get("date")}
                for inj in athlete.get("injuries") or []
                if isinstance(inj, dict)
            ]
            out.append(
                {
                    "espn_id": str(athlete.get("id") or "") or None,
                    "full_name": (athlete.get("displayName") or "").strip() or None,
                    "position": ((athlete.get("position") or {}).get("abbreviation")) or None,
                    "status": (
                        (status.get("type") or status.get("name"))
                        if isinstance(status, dict)
                        else status
                    ),
                    "injuries": injuries,
                }
            )
    if not out:
        raise SourceUnavailable("ESPN team roster returned no athletes")
    return out


def parse_espn_injuries(payload: bytes) -> list[dict[str, Any]]:
    """Every entry on ESPN's league injury report (all statuses, IR included)."""
    doc = json.loads(payload)
    groups = doc.get("injuries")
    if not isinstance(groups, list):
        raise SourceUnavailable("ESPN injury report has no 'injuries' list")
    out: list[dict[str, Any]] = []
    for group in groups:
        group_team = group.get("team") if isinstance(group, dict) else None
        group_abbr = group_team.get("abbreviation", "") if isinstance(group_team, dict) else ""
        for inj in (group.get("injuries") or []) if isinstance(group, dict) else []:
            athlete = inj.get("athlete") or {}
            team = athlete.get("team") or {}
            abbr = str((team.get("abbreviation") if isinstance(team, dict) else "") or group_abbr)
            status = inj.get("status")
            if isinstance(status, dict):
                status = status.get("name") or status.get("description")
            out.append(
                {
                    "team": _ESPN_TO_CANON.get(abbr.strip(), abbr.strip()) or None,
                    "espn_id": str(athlete.get("id") or "") or None,
                    "full_name": (athlete.get("displayName") or "").strip() or None,
                    "position": ((athlete.get("position") or {}).get("abbreviation")) or None,
                    "status": status,
                    "date": inj.get("date"),
                }
            )
    return out


# ---------------------------------------------------------------------------- capture


def build_snapshot(get: Getter, *, season: int, captured_at_utc: datetime) -> dict[str, Any]:
    """Fetch every source; raise :class:`SourceUnavailable` unless all are complete."""
    try:
        nflverse = parse_nflverse_latest_week(
            get(NFLVERSE_WEEKLY_ROSTERS_URL.format(season=season)), season=season
        )
        espn_rosters: dict[str, list[dict[str, Any]]] = {}
        for team in TEAM_IDS:
            abbr = _ESPN_PATH_ABBR.get(team, team).lower()
            espn_rosters[team] = parse_espn_team_roster(
                get(ESPN_TEAM_ROSTER_URL.format(team=abbr))
            )
        injuries = parse_espn_injuries(get(ESPN_INJURIES_URL))
    except SourceUnavailable:
        raise
    except Exception as error:  # network/HTTP/JSON failure in any source
        raise SourceUnavailable(f"{type(error).__name__}: {error}") from error
    return {
        "schema": SCHEMA,
        "captured_at_utc": ensure_utc(captured_at_utc, "captured_at_utc").isoformat(),
        "season": season,
        "team_count": len(espn_rosters),
        "sources": {
            "nflverse_weekly_rosters": {
                "url": NFLVERSE_WEEKLY_ROSTERS_URL.format(season=season),
                "week": nflverse["week"],
                "team_weeks": nflverse["team_weeks"],
                "team_count": len({r["team"] for r in nflverse["rows"]}),
                "row_count": len(nflverse["rows"]),
            },
            "espn_team_rosters": {
                "url": ESPN_TEAM_ROSTER_URL,
                "team_count": len(espn_rosters),
                "athlete_count": sum(len(v) for v in espn_rosters.values()),
            },
            "espn_injuries": {"url": ESPN_INJURIES_URL, "row_count": len(injuries)},
        },
        "nflverse_weekly_rosters": nflverse["rows"],
        "espn_team_rosters": espn_rosters,
        "espn_injuries": injuries,
    }


@dataclass(frozen=True, slots=True)
class CaptureResult:
    status: str  # "written" | "skipped" | "exists"
    name: str | None = None
    reason: str | None = None
    team_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "name": self.name,
            "reason": self.reason,
            "team_count": self.team_count,
        }


def capture_snapshot(
    container: _Container, get: Getter, *, season: int, now_utc: datetime | None = None
) -> CaptureResult:
    """Write one snapshot at ``now``; never overwrite; write nothing on any source outage."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    name = snapshot_blob_name(now)
    if container.download_blob(name) is not None:
        return CaptureResult("exists", name, "snapshot already exists")
    try:
        snapshot = build_snapshot(get, season=season, captured_at_utc=now)
    except SourceUnavailable as error:
        logger.warning("ROSTER_SNAPSHOT skipped (no data written): %s", error)
        return CaptureResult("skipped", None, str(error)[:300])
    data = json.dumps(snapshot, separators=(",", ":"), sort_keys=True).encode("utf-8")
    try:
        container.upload_blob_with_etag(name, data, None)  # create-only: fails if it exists
    except Exception as error:
        if type(error).__name__ == "ResourceExistsError":
            return CaptureResult("exists", name, "snapshot already exists")
        raise
    return CaptureResult("written", name, None, int(snapshot["team_count"]))


def capture_due(
    now_utc: datetime, kickoffs_utc: Iterable[datetime], existing_names: Iterable[str]
) -> str | None:
    """Why a capture is due this hour (``daily`` / ``prekick``), or ``None``.

    Daily: no snapshot yet for today's UTC date. Pre-kickoff: a game kicks off 30-90 min
    from now; with an hourly timer every kickoff falls in exactly one run's window.
    """
    now = ensure_utc(now_utc, "now_utc")
    for kickoff in kickoffs_utc:
        if PREKICK_EARLY <= ensure_utc(kickoff, "kickoff") - now < PREKICK_LATE:
            return "prekick"
    today = now.date()
    for name in existing_names:
        ts = parse_snapshot_time(name)
        if ts is not None and ts.date() == today:
            return None
    return "daily"


def todays_prefix(now_utc: datetime) -> str:
    return f"{BLOB_PREFIX}/{ensure_utc(now_utc, 'now_utc'):%Y-%m-%d}/"


# ---------------------------------------------------------------------------- loader


def latest_snapshot_name(names: Iterable[str], as_of_utc: datetime) -> str | None:
    """Name of the newest snapshot captured at or before ``as_of_utc``."""
    cutoff = ensure_utc(as_of_utc, "as_of_utc")
    best: tuple[datetime, str] | None = None
    for name in names:
        ts = parse_snapshot_time(name)
        if ts is not None and ts <= cutoff and (best is None or ts > best[0]):
            best = (ts, name)
    return best[1] if best else None


def date_prefixes(start: date, end: date) -> list[str]:
    days = (end - start).days
    return [f"{BLOB_PREFIX}/{start + timedelta(days=i):%Y-%m-%d}/" for i in range(days + 1)]


def load_snapshot_as_of(
    download: Callable[[str], bytes | None],
    list_names: Lister,
    as_of_utc: datetime,
    *,
    max_lookback_days: int = 14,
) -> dict[str, Any] | None:
    """Latest snapshot at or before ``as_of_utc`` (searching back ``max_lookback_days``).

    The returned document's ``captured_at_utc`` is re-checked against ``as_of_utc`` so a
    misnamed blob can never leak later information.
    """
    cutoff = ensure_utc(as_of_utc, "as_of_utc")
    for prefix in reversed(
        date_prefixes((cutoff - timedelta(days=max_lookback_days)).date(), cutoff.date())
    ):
        name = latest_snapshot_name(list_names(prefix), cutoff)
        if name is None:
            continue
        payload = download(name)
        if payload is None:
            continue
        doc: dict[str, Any] = json.loads(payload)
        captured = parse_utc(str(doc["captured_at_utc"]))
        if captured > cutoff:
            raise ValueError(f"snapshot {name} captured after its name's time")
        doc["blob_name"] = name
        return doc
    return None


def run_scheduled_capture(
    container: _Container,
    get: Getter,
    list_names: Lister,
    *,
    season: int,
    kickoffs_utc: Iterable[datetime],
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Hourly timer body: capture when a daily or pre-kickoff snapshot is due."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    reason = capture_due(now, kickoffs_utc, list_names(todays_prefix(now)))
    if reason is None:
        return {"status": "not_due"}
    result = capture_snapshot(container, get, season=season, now_utc=now)
    return {"due": reason, **result.as_dict()}
