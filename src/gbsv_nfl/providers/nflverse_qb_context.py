"""ESPN QBR (weekly), NGS passing (weekly) and depth-chart offensive starters from nflverse.

Stats only, no market data. Rows are compact aggregates cached via ``aggregate_cache``
(memory -> blob ``cache/stats_joint`` -> download) so board refreshes stay fast.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from dataclasses import astuple, dataclass
from typing import Any

import httpx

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
    """Last name token, letters only (matches research ``datafeat2.key``)."""
    if not name:
        return ""
    return re.sub(r"[^a-z]", "", name.lower().split(" ")[-1])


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
    by: dict[tuple[str, str], set[str]] = {}
    for row in csv.DictReader(_text(payload)):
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
    return tuple(DepthStarters(d, t, tuple(sorted(p))) for (d, t), p in sorted(by.items()))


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
            "qbr_week_v1",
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

    def depth(self, season: int) -> tuple[DepthStarters, ...]:
        data = cached_aggregate(
            "depth_offense_v1",
            season,
            lambda: [
                [r.date, r.team, list(r.players)]
                for r in parse_depth_csv(
                    self._get(DEPTH_URL.format(season=season), "nflverse_depth")
                )
            ],
            ttl_seconds=_TTL,
        )
        return tuple(DepthStarters(d, t, tuple(p)) for d, t, p in data)
