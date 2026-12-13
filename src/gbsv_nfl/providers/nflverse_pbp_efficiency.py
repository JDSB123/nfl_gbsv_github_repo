"""Team-game EPA/success-rate and QB dropback EPA aggregates from nflverse play-by-play.

Completed-game aggregates only (used as priors for later games). No market data.
"""

from __future__ import annotations

import csv
import gzip
import io
from dataclasses import astuple, dataclass
from typing import Any

import httpx

from gbsv_nfl.models.qb_identity import full_name_key, player_id_key
from gbsv_nfl.providers.aggregate_cache import cached_aggregate
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

PROVIDER = "nflverse_pbp"
PBP_RELEASE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
)
CURRENT_STATS_TTL_SECONDS = 3600
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}


@dataclass(frozen=True, slots=True)
class TeamGameEfficiency:
    season: int
    week: int
    offense: str
    defense: str
    epa_mean: float
    success_rate: float
    plays: int


@dataclass(frozen=True, slots=True)
class QbGameEfficiency:
    season: int
    week: int
    team: str
    passer: str
    qb_epa_sum: float
    dropbacks: int
    passer_id: str | None = None  # GSIS ID; names may collide even within one team/week
    cpoe_sum: float = 0.0  # sum of nflverse cpoe over dropbacks that carry one
    cpoe_n: int = 0


def _team(value: str | None) -> str:
    value = (value or "").strip()
    return _ALIASES.get(value, value)


UNIT_METRICS = (
    "epa",
    "sr",
    "pass_epa",
    "rush_epa",
    "expl",
    "to",
    "sack",
    "third",
    "rz_td",
    "st_epa",
)
_ST_PLAYS = frozenset({"kickoff", "punt", "field_goal", "extra_point"})


@dataclass(frozen=True, slots=True)
class UnitGameEfficiency:
    """Per offense-vs-defense game unit rates (None when the game had no such plays)."""

    season: int
    week: int
    offense: str
    defense: str
    epa: float | None
    sr: float | None
    pass_epa: float | None
    rush_epa: float | None
    expl: float | None
    to: float | None
    sack: float | None
    third: float | None
    rz_td: float | None
    st_epa: float | None
    # Drives that reached the opponent 20 (denominator of rz_td); 0 in pre-v4 caches.
    rz_drives: int = 0


def _num(value: str | None) -> float | None:
    if value is None or value in ("", "NA"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _mean(acc: list[float]) -> float | None:
    return acc[0] / acc[1] if acc[1] else None


def aggregate_pbp_csv(
    payload: bytes,
) -> tuple[tuple[TeamGameEfficiency, ...], tuple[QbGameEfficiency, ...]]:
    teams, qbs, _ = aggregate_pbp_all(payload)
    return teams, qbs


def aggregate_pbp_all(
    payload: bytes,
) -> tuple[
    tuple[TeamGameEfficiency, ...], tuple[QbGameEfficiency, ...], tuple[UnitGameEfficiency, ...]
]:
    """One pass over a pbp CSV: team EPA/SR, QB dropback EPA, and unit matchup rates."""
    # Stream-decompress: a season of pbp is ~150 MB of text; never materialise it (Flex memory).
    raw: Any = io.BytesIO(payload)
    if payload[:2] == b"\x1f\x8b":
        raw = gzip.GzipFile(fileobj=raw)
    reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline=""))
    teams: dict[tuple[int, int, str, str], list[float]] = {}
    qbs: dict[tuple[int, int, str, str], list[float]] = {}
    qb_names: dict[tuple[int, int, str, str], tuple[str, str | None]] = {}
    # scrimmage accumulators: [sum, count] per metric
    unit: dict[tuple[int, int, str, str], dict[str, list[float]]] = {}
    third: dict[tuple[int, int, str], list[float]] = {}
    drives: dict[tuple[int, int, str, str], bool] = {}
    st: dict[tuple[int, int, str], float] = {}
    for row in reader:
        try:
            season, week = int(row["season"]), int(row["week"])
        except (KeyError, TypeError, ValueError):
            continue
        off, dfn = _team(row.get("posteam")), _team(row.get("defteam"))
        if not off:
            continue
        play_type = row.get("play_type")
        epa = _num(row.get("epa"))
        okey = (season, week, off)
        conv, fail = _num(row.get("third_down_converted")), _num(row.get("third_down_failed"))
        if conv == 1 or fail == 1:
            t3 = third.setdefault(okey, [0.0, 0.0])
            t3[0] += conv or 0.0
            t3[1] += 1
        yl, down = _num(row.get("yardline_100")), _num(row.get("down"))
        if yl is not None and yl <= 20 and down is not None:
            dkey = (season, week, off, row.get("drive") or "")
            scored = _num(row.get("touchdown")) == 1 and _team(row.get("td_team")) == off
            drives[dkey] = drives.get(dkey, False) or scored
        if play_type in _ST_PLAYS and epa is not None:
            st[okey] = st.get(okey, 0.0) + epa
        if not dfn:
            continue
        if play_type in {"pass", "run"} and epa is not None:
            success = _num(row.get("success")) or 0.0
            acc = teams.setdefault((season, week, off, dfn), [0.0, 0.0, 0])
            acc[0] += epa
            acc[1] += success
            acc[2] += 1
            u = unit.setdefault(
                (season, week, off, dfn),
                {
                    m: [0.0, 0.0]
                    for m in ("epa", "sr", "pass_epa", "rush_epa", "expl", "to", "sack")
                },
            )
            is_pass = play_type == "pass"
            yards = _num(row.get("yards_gained"))
            u["epa"][0] += epa
            u["epa"][1] += 1
            u["sr"][0] += success
            u["sr"][1] += 1
            u["pass_epa" if is_pass else "rush_epa"][0] += epa
            u["pass_epa" if is_pass else "rush_epa"][1] += 1
            u["expl"][0] += float(yards is not None and yards >= (20 if is_pass else 10))
            u["expl"][1] += 1
            u["to"][0] += (_num(row.get("interception")) or 0.0) + (
                _num(row.get("fumble_lost")) or 0.0
            )
            u["to"][1] += 1
            sack = _num(row.get("sack"))
            if sack is not None:
                u["sack"][0] += sack
                u["sack"][1] += 1
        passer = (row.get("passer_player_name") or "").strip()
        if passer.lower() in {"na", "nan", "none", "null"}:
            passer = ""
        passer_id = (row.get("passer_player_id") or "").strip()
        if passer_id.lower() in {"na", "nan", "none", "null"}:
            passer_id = ""
        if (
            (passer or passer_id)
            and row.get("qb_dropback") in {"1", "1.0"}
            and _num(row.get("qb_epa")) is not None
        ):
            key = (
                season,
                week,
                off,
                player_id_key(passer_id) or f"name:{full_name_key(passer)}",
            )
            qb_names.setdefault(key, (passer, passer_id or None))
            q = qbs.setdefault(key, [0.0, 0, 0.0, 0])
            q[0] += float(row["qb_epa"])
            q[1] += 1
            cpoe = _num(row.get("cpoe"))
            if cpoe is not None:
                q[2] += cpoe
                q[3] += 1
    team_rows = tuple(
        TeamGameEfficiency(s, w, o, d, a[0] / a[2], a[1] / a[2], int(a[2]))
        for (s, w, o, d), a in teams.items()
        if a[2] > 0
    )
    qb_rows = tuple(
        QbGameEfficiency(
            s,
            w,
            t,
            qb_names[(s, w, t, key)][0],
            q[0],
            int(q[1]),
            qb_names[(s, w, t, key)][1],
            q[2],
            int(q[3]),
        )
        for (s, w, t, key), q in qbs.items()
    )
    rz: dict[tuple[int, int, str], list[float]] = {}
    for (s, w, o, _), scored in drives.items():
        acc2 = rz.setdefault((s, w, o), [0.0, 0.0])
        acc2[0] += float(scored)
        acc2[1] += 1
    unit_rows = tuple(
        UnitGameEfficiency(
            s,
            w,
            o,
            d,
            _mean(u["epa"]),
            _mean(u["sr"]),
            _mean(u["pass_epa"]),
            _mean(u["rush_epa"]),
            _mean(u["expl"]),
            _mean(u["to"]),
            _mean(u["sack"]),
            _mean(third.get((s, w, o), [0.0, 0.0])),
            _mean(rz.get((s, w, o), [0.0, 0.0])),
            st.get((s, w, o)),
            int(rz.get((s, w, o), [0.0, 0.0])[1]),
        )
        for (s, w, o, d), u in unit.items()
    )
    return team_rows, qb_rows, unit_rows


class NflversePbpEfficiency:
    def __init__(self, raw_store: RawObjectStore, *, client: httpx.Client | None = None) -> None:
        self._raw_store = raw_store
        self._client = client or create_resilient_instrumented_client(
            timeout=120.0,
            max_retries=3,
            follow_redirects=True,
            headers={"User-Agent": "gbsv-nfl-pbp-efficiency/0.1"},
        )

    def fetch(
        self, season: int
    ) -> tuple[tuple[TeamGameEfficiency, ...], tuple[QbGameEfficiency, ...]]:
        teams, qbs, _ = self.fetch_all(season)
        return teams, qbs

    def fetch_all(
        self, season: int
    ) -> tuple[
        tuple[TeamGameEfficiency, ...],
        tuple[QbGameEfficiency, ...],
        tuple[UnitGameEfficiency, ...],
    ]:
        """Aggregates for ``season`` (memory -> blob ``cache/stats_joint`` -> download)."""

        def build() -> list[list[list[Any]]]:
            # Raw pbp (~20-30 MB/season) is not persisted: only the small aggregate is cached.
            response = self._client.get(PBP_RELEASE_URL.format(season=season))
            response.raise_for_status()
            t, q, u = aggregate_pbp_all(response.content)
            del response
            return [[list(astuple(r)) for r in rows] for rows in (t, q, u)]

        # v1 discarded canonical passer IDs; v2 had no per-QB cpoe; v3 had no rz_drives.
        data = cached_aggregate(
            "pbp_units_v4_rzdrives", season, build, ttl_seconds=CURRENT_STATS_TTL_SECONDS
        )
        return (
            tuple(TeamGameEfficiency(*r) for r in data[0]),
            tuple(QbGameEfficiency(*r) for r in data[1]),
            tuple(UnitGameEfficiency(*r) for r in data[2]),
        )

    def segment_rows(self, season: int) -> list[tuple[Any, ...]]:
        """1H/1Q team-game rows for the stats-only segment score model (cached aggregate)."""
        from gbsv_nfl.models.segment_scores import fetch_segment_rows

        return fetch_segment_rows(self._client, (season,))
