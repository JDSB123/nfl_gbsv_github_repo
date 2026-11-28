"""Immutable nflverse play-by-play adapter for period labels and team aggregates.

Period scores are labels only. They must never be copied into pre-kickoff
features, and full-game scores must never stand in for a missing quarter/half.
The completed-game red-zone and conversion aggregates emitted here likewise become
features only through a strictly prior-game rolling transformation.
"""

from __future__ import annotations

import csv
import gzip
import io
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

PROVIDER = "nflverse_pbp"
PBP_RELEASE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
    "play_by_play_{season}.csv.gz"
)
REQUIRED_COLUMNS = (
    "game_id",
    "season",
    "week",
    "qtr",
    "play_id",
    "total_home_score",
    "total_away_score",
    "home_team",
    "away_team",
)
EFFICIENCY_COLUMNS = (
    "posteam",
    "yardline_100",
    "down",
    "drive",
    "third_down_converted",
    "third_down_failed",
    "fourth_down_converted",
    "fourth_down_failed",
    "touchdown",
    "td_team",
)


@dataclass(frozen=True, slots=True)
class PeriodBoxScore:
    provider_game_id: str
    season: int
    week: int
    home_team_id: str
    away_team_id: str
    home_score_1q: int | None
    away_score_1q: int | None
    home_score_1h: int | None
    away_score_1h: int | None
    raw_payload_ref: str
    source_quality_flags: tuple[str, ...]
    # Completed-game PBP aggregates. These are deliberately raw counts rather than
    # current-game rates; the feature layer turns them into prior-game rolling rates.
    home_red_zone_opportunities: int | None = None
    away_red_zone_opportunities: int | None = None
    home_red_zone_touchdowns: int | None = None
    away_red_zone_touchdowns: int | None = None
    home_third_down_attempts: int | None = None
    away_third_down_attempts: int | None = None
    home_third_down_conversions: int | None = None
    away_third_down_conversions: int | None = None
    home_fourth_down_attempts: int | None = None
    away_fourth_down_attempts: int | None = None
    home_fourth_down_conversions: int | None = None
    away_fourth_down_conversions: int | None = None


class NflversePlayByPlay:
    def __init__(
        self,
        raw_store: RawObjectStore,
        *,
        client: httpx.Client | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self._raw_store = raw_store
        self._client = client or create_resilient_instrumented_client(
            timeout=timeout_seconds,
            max_retries=3,
            follow_redirects=True,
            headers={"User-Agent": "gbsv-nfl-pbp-ingestion/0.1"},
        )

    def fetch(self, season: int) -> tuple[PeriodBoxScore, ...]:
        if season < 1999:
            raise ValueError("nflverse play-by-play is documented from 1999")
        retrieved_at = datetime.now(UTC)
        url = PBP_RELEASE_URL.format(season=season)
        response = self._client.get(url)
        response.raise_for_status()
        payload = response.content
        raw_ref = self._raw_store.persist_bytes(PROVIDER, payload, retrieved_at, suffix=".gz")
        return normalize_pbp_csv(payload, season=season, raw_payload_ref=raw_ref.relative_path)


def normalize_pbp_csv(
    csv_payload: bytes,
    *,
    season: int,
    raw_payload_ref: str = "",
) -> tuple[PeriodBoxScore, ...]:
    text = _decode_pbp_bytes(csv_payload)
    reader = csv.DictReader(io.StringIO(text, newline=""))
    columns = tuple(reader.fieldnames or ())
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"nflverse pbp schema missing columns: {missing}")
    has_quarter_end = "quarter_end" in columns
    has_efficiency_columns = all(column in columns for column in EFFICIENCY_COLUMNS)
    pending: dict[str, dict[str, Any]] = {}
    for row in reader:
        if _parse_int_optional(row, "season") != season:
            continue
        game_id = (row.get("game_id") or "").strip()
        if not game_id:
            continue
        bucket = pending.setdefault(
            game_id,
            {
                "season": _parse_int_optional(row, "season"),
                "week": _parse_int_optional(row, "week"),
                "home_team": (row.get("home_team") or "").strip(),
                "away_team": (row.get("away_team") or "").strip(),
                "q1": None,
                "q2": None,
                "used_quarter_end": False,
                "efficiency_by_team": {},
            },
        )
        if has_efficiency_columns:
            _accumulate_efficiency(bucket, row)

        quarter = _parse_int_optional(row, "qtr")
        play_id = _parse_int_optional(row, "play_id")
        if quarter not in {1, 2} or play_id is None:
            continue
        home_score = _parse_int_optional(row, "total_home_score")
        away_score = _parse_int_optional(row, "total_away_score")
        if home_score is None or away_score is None:
            continue
        end_flag = _is_quarter_end(row.get("quarter_end")) if has_quarter_end else False
        if not end_flag:
            continue
        key = "q1" if quarter == 1 else "q2"
        current = bucket[key]
        candidate = (play_id, home_score, away_score, end_flag)
        if current is None:
            bucket[key] = candidate
        else:
            current_play, _h, _a, current_end = current
            replace = end_flag and not current_end
            later_same_class = play_id >= current_play and end_flag == current_end
            if replace or later_same_class:
                bucket[key] = candidate
        if end_flag:
            bucket["used_quarter_end"] = True

    records: list[PeriodBoxScore] = []
    for game_id, item in pending.items():
        try:
            home = resolve_team(str(item["home_team"]))
            away = resolve_team(str(item["away_team"]))
        except ValueError:
            continue
        season_value = item["season"]
        week_value = item["week"]
        if not isinstance(season_value, int) or not isinstance(week_value, int):
            continue
        q1 = item["q1"]
        q2 = item["q2"]
        flags = [
            "period_scores_from_pbp_only",
            "full_game_scores_never_substituted",
            "explicit_quarter_end_required",
        ]
        if item["used_quarter_end"]:
            flags.append("quarter_end_row")
        if has_efficiency_columns:
            flags.append("pbp_red_zone_and_conversion_aggregates")
        else:
            flags.append("pbp_efficiency_schema_unavailable")
        home_efficiency = _team_efficiency(item, home.team_id, available=has_efficiency_columns)
        away_efficiency = _team_efficiency(item, away.team_id, available=has_efficiency_columns)
        records.append(
            PeriodBoxScore(
                provider_game_id=game_id,
                season=season_value,
                week=week_value,
                home_team_id=home.team_id,
                away_team_id=away.team_id,
                home_score_1q=None if q1 is None else int(q1[1]),
                away_score_1q=None if q1 is None else int(q1[2]),
                home_score_1h=None if q2 is None else int(q2[1]),
                away_score_1h=None if q2 is None else int(q2[2]),
                raw_payload_ref=raw_payload_ref,
                source_quality_flags=tuple(flags),
                home_red_zone_opportunities=home_efficiency["red_zone_opportunities"],
                away_red_zone_opportunities=away_efficiency["red_zone_opportunities"],
                home_red_zone_touchdowns=home_efficiency["red_zone_touchdowns"],
                away_red_zone_touchdowns=away_efficiency["red_zone_touchdowns"],
                home_third_down_attempts=home_efficiency["third_down_attempts"],
                away_third_down_attempts=away_efficiency["third_down_attempts"],
                home_third_down_conversions=home_efficiency["third_down_conversions"],
                away_third_down_conversions=away_efficiency["third_down_conversions"],
                home_fourth_down_attempts=home_efficiency["fourth_down_attempts"],
                away_fourth_down_attempts=away_efficiency["fourth_down_attempts"],
                home_fourth_down_conversions=home_efficiency["fourth_down_conversions"],
                away_fourth_down_conversions=away_efficiency["fourth_down_conversions"],
            )
        )
    return tuple(records)


def _empty_efficiency() -> dict[str, Any]:
    return {
        "red_zone_drives": set(),
        "red_zone_touchdown_drives": set(),
        "third_down_attempts": 0,
        "third_down_conversions": 0,
        "fourth_down_attempts": 0,
        "fourth_down_conversions": 0,
    }


def _canonical_team_id(value: str | None) -> str | None:
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        return resolve_team(raw).team_id
    except ValueError:
        return None


def _drive_key(row: dict[str, str | None]) -> str | None:
    raw = (row.get("drive") or "").strip()
    if not raw:
        return None
    try:
        return str(int(float(raw)))
    except ValueError:
        return None


def _is_true(value: str | None) -> bool:
    raw = (value or "").strip().lower()
    return raw in {"1", "1.0", "true", "t", "yes"}


def _accumulate_efficiency(bucket: dict[str, Any], row: dict[str, str | None]) -> None:
    """Accumulate one offence's completed-game PBP counts without guessing plays.

    A red-zone opportunity is a unique offensive drive with a scrimmage down at or
    inside the opponent's 20. Third/fourth attempts are the provider's explicit
    converted/failed events, which excludes penalties and administrative rows.
    """
    team_id = _canonical_team_id(row.get("posteam"))
    if team_id is None:
        return
    by_team = bucket["efficiency_by_team"]
    stats = by_team.setdefault(team_id, _empty_efficiency())

    third_converted = _is_true(row.get("third_down_converted"))
    third_failed = _is_true(row.get("third_down_failed"))
    if third_converted != third_failed:
        stats["third_down_attempts"] += 1
        stats["third_down_conversions"] += int(third_converted)

    fourth_converted = _is_true(row.get("fourth_down_converted"))
    fourth_failed = _is_true(row.get("fourth_down_failed"))
    if fourth_converted != fourth_failed:
        stats["fourth_down_attempts"] += 1
        stats["fourth_down_conversions"] += int(fourth_converted)

    down = _parse_int_optional(row, "down")
    yardline = _parse_float_optional(row, "yardline_100")
    drive = _drive_key(row)
    if (
        down not in {1, 2, 3, 4}
        or yardline is None
        or not 0.0 <= yardline <= 20.0
        or drive is None
    ):
        return
    stats["red_zone_drives"].add(drive)
    touchdown_team = _canonical_team_id(row.get("td_team"))
    if _is_true(row.get("touchdown")) and touchdown_team == team_id:
        stats["red_zone_touchdown_drives"].add(drive)


def _team_efficiency(
    item: dict[str, Any],
    team_id: str,
    *,
    available: bool,
) -> dict[str, int | None]:
    if not available:
        return {
            "red_zone_opportunities": None,
            "red_zone_touchdowns": None,
            "third_down_attempts": None,
            "third_down_conversions": None,
            "fourth_down_attempts": None,
            "fourth_down_conversions": None,
        }
    stats = item["efficiency_by_team"].get(team_id, _empty_efficiency())
    return {
        "red_zone_opportunities": len(stats["red_zone_drives"]),
        "red_zone_touchdowns": len(stats["red_zone_touchdown_drives"]),
        "third_down_attempts": int(stats["third_down_attempts"]),
        "third_down_conversions": int(stats["third_down_conversions"]),
        "fourth_down_attempts": int(stats["fourth_down_attempts"]),
        "fourth_down_conversions": int(stats["fourth_down_conversions"]),
    }


def _decode_pbp_bytes(payload: bytes) -> str:
    if len(payload) >= 2 and payload[0] == 0x1F and payload[1] == 0x8B:
        payload = gzip.decompress(payload)
    return payload.decode("utf-8-sig", errors="strict")


def _parse_int_optional(row: dict[str, str | None], field: str) -> int | None:
    raw = (row.get(field) or "").strip()
    if not raw:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


def _parse_float_optional(row: dict[str, str | None], field: str) -> float | None:
    raw = (row.get(field) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _is_quarter_end(value: str | None) -> bool:
    raw = (value or "").strip().lower()
    return raw in {"1", "1.0", "true", "t", "yes"}
