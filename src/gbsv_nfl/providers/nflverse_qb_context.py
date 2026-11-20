"""ESPN QBR (weekly), NGS passing (weekly) and depth-chart offensive starters from nflverse.

Stats only, no market data. Rows are compact aggregates cached via ``aggregate_cache``
(memory -> blob ``cache/stats_joint`` -> download) so board refreshes stay fast.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
from collections.abc import Iterable
from dataclasses import astuple, dataclass
from typing import Any

import httpx

from gbsv_nfl.models.qb_identity import full_name_key
from gbsv_nfl.providers.aggregate_cache import cached_aggregate
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
QBR_URL = BASE + "espn_data/qbr_week_level.csv.gz"
NGS_URL = BASE + "nextgen_stats/ngs_passing.csv.gz"
DEPTH_URL = BASE + "depth_charts/depth_charts_{season}.csv.gz"
_QBR_TEAMS = {"WSH": "WAS", "LAR": "LA", "OAK": "LV", "SD": "LAC", "STL": "LA"}
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
# 2025+ depth snapshots: the offensive personnel group is "3WR 1TE" (others are defense / ST).
OFFENSE_GROUPS = frozenset({"3WR 1TE"})
_TTL = 6 * 3600


@dataclass(frozen=True, slots=True)
class QbrWeekRow:
    season: int
    week: int
    team: str
    name_key: str
    qbr_total: float
    qb_plays: float


@dataclass(frozen=True, slots=True)
class NgsWeekRow:
    season: int
    week: int
    name_key: str
    attempts: float
    time_to_throw: float


@dataclass(frozen=True, slots=True)
class DepthStarters:
    """Offensive depth-chart starters (pos_rank 1) for one team on one UTC snapshot date."""

    date: str
    team: str
    players: tuple[str, ...]


def qbr_key(name: str | None) -> str:
    """Full-name identity; a shared surname is not evidence of a shared player."""
    return full_name_key(name)


def ngs_key(name: str | None) -> str:
    return re.sub(r"[^a-z]", "", (name or "").lower())


def schedule_ngs_key(name: str | None) -> str:
    """Schedule-name key used by research ``datafeat.ngs`` (drops space . ' - only)."""
    out = (name or "").lower()
    for ch in (" ", ".", "'", "-"):
        out = out.replace(ch, "")
    return out


def _f(value: str | None) -> float | None:
    if value is None or value in ("", "NA"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _text(payload: bytes) -> io.TextIOWrapper:
    """Stream-decode (depth charts are ~60 MB of text per season)."""
    raw: Any = io.BytesIO(payload)
    if payload[:2] == b"\x1f\x8b":
        raw = gzip.GzipFile(fileobj=raw)
    return io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")


def parse_qbr_csv(payload: bytes, *, min_season: int = 0) -> tuple[QbrWeekRow, ...]:
    out: list[QbrWeekRow] = []
    for row in csv.DictReader(_text(payload)):
        if row.get("season_type") != "Regular":
            continue
        try:
            season, week = int(row["season"]), int(row["game_week"])
        except (KeyError, TypeError, ValueError):
            continue
        qbr, plays = _f(row.get("qbr_total")), _f(row.get("qb_plays"))
        if season < min_season or qbr is None or plays is None:
            continue
        team = (row.get("team_abb") or "").strip()
        team = _ALIASES.get(_QBR_TEAMS.get(team, team), _QBR_TEAMS.get(team, team))
        out.append(QbrWeekRow(season, week, team, qbr_key(row.get("name_display")), qbr, plays))
    return tuple(out)


def parse_ngs_csv(payload: bytes, *, min_season: int = 0) -> tuple[NgsWeekRow, ...]:
    out: list[NgsWeekRow] = []
    for row in csv.DictReader(_text(payload)):
        try:
            season, week = int(row["season"]), int(row["week"])
        except (KeyError, TypeError, ValueError):
            continue
        att, ttt = _f(row.get("attempts")), _f(row.get("avg_time_to_throw"))
        if week <= 0 or season < min_season or att is None or ttt is None:
            continue
        out.append(NgsWeekRow(season, week, ngs_key(row.get("player_display_name")), att, ttt))
    return tuple(out)


def parse_depth_csv(payload: bytes) -> tuple[DepthStarters, ...]:
    return parse_depth_all(payload)[0]


def parse_depth_all(
    payload: bytes,
) -> tuple[tuple[DepthStarters, ...], dict[str, tuple[str, ...]]]:
    """Offensive starters per snapshot date, and each team's QB order (latest snapshot)."""
    by: dict[tuple[str, str], set[str]] = {}
    qbs: dict[str, tuple[str, dict[int, str]]] = {}
    for row in csv.DictReader(_text(payload)):
        if (row.get("pos_abb") or "").strip() == "QB":
            qt = (row.get("team") or "").strip()
            qt = _ALIASES.get(qt, qt)
            qdt = (row.get("dt") or "").strip()
            name = (row.get("player_name") or "").strip()
            try:
                rank = int(float(row.get("pos_rank") or ""))
            except ValueError:
                rank = 0
            if qt and qdt and name and rank > 0:
                cur = qbs.get(qt)
                if cur is None or qdt > cur[0]:
                    qbs[qt] = (qdt, {rank: name})
                elif qdt == cur[0]:
                    cur[1].setdefault(rank, name)
        if (row.get("pos_rank") or "").strip() not in {"1", "1.0"}:
            continue
        if (row.get("pos_grp") or "").strip() not in OFFENSE_GROUPS:
            continue
        pid = (row.get("gsis_id") or "").strip()
        dt = (row.get("dt") or "").strip()
        team = (row.get("team") or "").strip()
        if not pid or len(dt) < 10 or not team:
            continue
        by.setdefault((dt[:10], _ALIASES.get(team, team)), set()).add(pid)
    starters = tuple(DepthStarters(d, t, tuple(sorted(p))) for (d, t), p in sorted(by.items()))
    order = {t: tuple(n for _, n in sorted(r.items())) for t, (_, r) in qbs.items()}
    return starters, order


ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
QB_OUT_STATUSES = frozenset({"out", "doubtful", "injured reserve", "reserve/injured", "ir"})
QB_IR_STATUSES = frozenset({"injured reserve", "reserve/injured", "ir"})
_ESPN_TEAMS = {"WSH": "WAS", "LAR": "LA"}
_NAME_SUFFIX = re.compile(r"\s+(jr|sr|ii|iii|iv|v)\.?$", re.IGNORECASE)


def qb_name_key(name: str | None) -> str:
    """Full-name key for injury/depth matching (suffix stripped, letters only)."""
    return re.sub(r"[^a-z]", "", _NAME_SUFFIX.sub("", (name or "").strip()).lower())


def parse_espn_qb_injuries(
    payload: bytes, *, statuses: frozenset[str] = QB_OUT_STATUSES
) -> dict[str, list[str]]:
    """Explicit QB injury status; an injury listing does not verify an active starter.

    ESPN may put team abbreviation on the group instead of the athlete. Prefer
    athlete identity when present, never infer the team from an athlete name.
    """
    doc = json.loads(payload)
    out: dict[str, set[str]] = {}
    for team in doc.get("injuries", []):
        group = team.get("team") or {}
        group_abbr = group.get("abbreviation", "") if isinstance(group, dict) else ""
        for inj in team.get("injuries", []):
            athlete = inj.get("athlete") or {}
            if (athlete.get("position") or {}).get("abbreviation") != "QB":
                continue
            status = inj.get("status")
            if isinstance(status, dict):
                status = status.get("name") or status.get("description")
            if str(status or "").strip().lower() not in statuses:
                continue
            athlete_team = athlete.get("team") or {}
            athlete_abbr = (
                athlete_team.get("abbreviation", "")
                if isinstance(athlete_team, dict)
                else ""
            )
            abbr = str(athlete_abbr or group_abbr or "").strip()
            abbr = _ESPN_TEAMS.get(abbr, abbr)
            key = qb_name_key(athlete.get("displayName"))
            if abbr and key:
                out.setdefault(abbr, set()).add(key)
    return {t: sorted(v) for t, v in out.items()}

ESPN_ROSTER_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team}/roster"
_ESPN_ABBR = {"WAS": "wsh", "LA": "lar"}
# Roster/injury designations that make a QB unavailable for the whole period.
QB_ROSTER_LONG_STATUSES = frozenset(
    {
        "injured reserve",
        "ir",
        "reserve/injured",
        "pup",
        "physically unable to perform",
        "reserve/pup",
        "suspended",
        "suspension",
        "reserve/suspended",
        "non-football injury",
        "reserve/non-football injury",
        "nfi",
        "injured-reserve",
    }
)
# Designations that rule a QB out for the current game week only.
QB_ROSTER_WEEK_STATUSES = frozenset({"out", "doubtful", "inactive"})


def parse_espn_roster_qb_status(payload: bytes) -> dict[str, dict[str, str]]:
    """QB name key -> {"status", "scope"} for unavailable QBs on one ESPN team roster.

    ``scope`` is ``long`` (IR, PUP, suspended, NFI) or ``week`` (Out, Doubtful,
    Inactive). Active and Questionable QBs are omitted.
    """
    doc = json.loads(payload)
    out: dict[str, dict[str, str]] = {}
    for group in doc.get("athletes", []) or []:
        for athlete in (group.get("items") or []) if isinstance(group, dict) else []:
            if (athlete.get("position") or {}).get("abbreviation") != "QB":
                continue
            labels = [
                str(inj.get("status") or "").strip()
                for inj in athlete.get("injuries") or []
                if isinstance(inj, dict)
            ]
            status = athlete.get("status")
            if isinstance(status, dict):
                labels.append(str(status.get("type") or status.get("name") or "").strip())
            key = qb_name_key(athlete.get("displayName"))
            if not key:
                continue
            for label in labels:
                low = label.lower()
                if low in QB_ROSTER_LONG_STATUSES:
                    out[key] = {"status": label, "scope": "long"}
                    break
                if low in QB_ROSTER_WEEK_STATUSES:
                    out.setdefault(key, {"status": label, "scope": "week"})
    return out


INJURY_REPORT_STATUSES = frozenset({"Out", "Doubtful", "Questionable"})


@dataclass(frozen=True, slots=True)
class EspnInjuryRow:
    """Current ESPN injury-report entry, shaped like an nflverse injury row."""

    team: str
    full_name: str
    report_status: str
    position: str
    season: int = 0
    week: int = 0


def parse_espn_injury_report(payload: bytes) -> list[dict[str, str]]:
    """All Out/Doubtful/Questionable players on ESPN's current report (IR excluded:
    nflverse weekly reports, which the availability model was fit on, do not list IR)."""
    doc = json.loads(payload)
    out: list[dict[str, str]] = []
    for team in doc.get("injuries", []):
        for inj in team.get("injuries", []):
            status = inj.get("status")
            if status not in INJURY_REPORT_STATUSES:
                continue
            athlete = inj.get("athlete") or {}
            abbr = ((athlete.get("team") or {}).get("abbreviation") or "").strip()
            abbr = _ESPN_TEAMS.get(abbr, abbr)
            name = (athlete.get("displayName") or "").strip()
            if abbr and name:
                pos = ((athlete.get("position") or {}).get("abbreviation") or "").strip()
                out.append({"team": abbr, "full_name": name, "status": status, "position": pos})
    return out


class NflverseQbContext:
    def __init__(self, raw_store: RawObjectStore, *, client: httpx.Client | None = None) -> None:
        self._raw_store = raw_store
        self._client = client or create_resilient_instrumented_client(
            timeout=120.0,
            max_retries=3,
            follow_redirects=True,
            headers={"User-Agent": "gbsv-nfl-qb-context/0.1"},
        )

    def _get(self, url: str, provider: str) -> bytes:
        response = self._client.get(url)
        response.raise_for_status()
        # Raw files are not persisted (depth is ~12 MB gz); only small aggregates are cached.
        return response.content

    def qbr(self, min_season: int) -> tuple[QbrWeekRow, ...]:
        data = cached_aggregate(
            "qbr_week_v2_full_names",
            min_season,
            lambda: [
                list(astuple(r))
                for r in parse_qbr_csv(self._get(QBR_URL, "nflverse_qbr"), min_season=min_season)
            ],
            ttl_seconds=_TTL,
            final=False,
        )
        return tuple(QbrWeekRow(*r) for r in data)

    def ngs(self, min_season: int) -> tuple[NgsWeekRow, ...]:
        data = cached_aggregate(
            "ngs_passing_v1",
            min_season,
            lambda: [
                list(astuple(r))
                for r in parse_ngs_csv(self._get(NGS_URL, "nflverse_ngs"), min_season=min_season)
            ],
            ttl_seconds=_TTL,
            final=False,
        )
        return tuple(NgsWeekRow(*r) for r in data)

    def _depth(self, season: int) -> Any:
        def build() -> dict[str, Any]:
            starters, qbs = parse_depth_all(
                self._get(DEPTH_URL.format(season=season), "nflverse_depth")
            )
            return {
                "starters": [[r.date, r.team, list(r.players)] for r in starters],
                "qbs": {t: list(v) for t, v in qbs.items()},
            }

        return cached_aggregate("depth_v2", season, build, ttl_seconds=_TTL)

    def depth(self, season: int) -> tuple[DepthStarters, ...]:
        return tuple(DepthStarters(d, t, tuple(p)) for d, t, p in self._depth(season)["starters"])

    def depth_qbs(self, season: int) -> dict[str, tuple[str, ...]]:
        """Team -> QB names in depth-chart order (latest snapshot)."""
        return {t: tuple(v) for t, v in self._depth(season)["qbs"].items()}

    def espn_qb_out(self) -> dict[str, frozenset[str]]:
        """Team -> normalized names of QBs ESPN lists as Out/Doubtful/Injured Reserve."""
        data = cached_aggregate(
            "espn_qb_injuries_v1",
            None,
            lambda: parse_espn_qb_injuries(self._get(ESPN_INJURIES_URL, "espn_injuries")),
            ttl_seconds=3600,
            final=False,
        )
        return {t: frozenset(v) for t, v in data.items()}

    def espn_qb_ir(self) -> dict[str, frozenset[str]]:
        """Long-term IR status, distinct from current-week Out/Doubtful."""
        data = cached_aggregate(
            "espn_qb_ir_v1",
            None,
            lambda: parse_espn_qb_injuries(
                self._get(ESPN_INJURIES_URL, "espn_injuries"), statuses=QB_IR_STATUSES
            ),
            ttl_seconds=3600,
            final=False,
        )
        return {t: frozenset(v) for t, v in data.items()}

    def espn_roster_qb_status(self, teams: Iterable[str]) -> dict[str, dict[str, dict[str, str]]]:
        """Team -> unavailable QB statuses from each team's ESPN roster (free, cached 1 h).

        A team whose roster fetch fails is omitted, so its QBs are never discarded on
        missing evidence.
        """
        out: dict[str, dict[str, dict[str, str]]] = {}
        for team in sorted(set(teams)):
            abbr = _ESPN_ABBR.get(team, team).lower()
            try:
                url = ESPN_ROSTER_URL.format(team=abbr)

                def build(url: str = url) -> dict[str, dict[str, str]]:
                    return parse_espn_roster_qb_status(self._get(url, "espn_roster"))

                out[team] = cached_aggregate(
                    f"espn_roster_qb_status_v1_{team}", None, build, ttl_seconds=3600, final=False
                )
            except Exception:
                continue
        return out

    def espn_injury_report(self, *, season: int, week: int) -> tuple[EspnInjuryRow, ...]:
        """ESPN's current injury report stamped as (season, week) for availability fallback."""
        data = cached_aggregate(
            "espn_injury_report_v1",
            None,
            lambda: parse_espn_injury_report(self._get(ESPN_INJURIES_URL, "espn_injuries")),
            ttl_seconds=3600,
            final=False,
        )
        return tuple(
            EspnInjuryRow(
                team=r["team"],
                full_name=r["full_name"],
                report_status=r["status"],
                position=r["position"],
                season=season,
                week=week,
            )
            for r in data
        )

    def espn_team_roster(self, team: str) -> list[dict[str, Any]]:
        """Full ESPN team roster (status + injury designations), cached 1 h like the QB view."""
        from gbsv_nfl.storage.roster_snapshots import parse_espn_team_roster

        url = ESPN_ROSTER_URL.format(team=_ESPN_ABBR.get(team, team).lower())
        data: list[dict[str, Any]] = cached_aggregate(
            f"espn_team_roster_v1_{team}",
            None,
            lambda: parse_espn_team_roster(self._get(url, "espn_roster")),
            ttl_seconds=3600,
            final=False,
        )
        return data
