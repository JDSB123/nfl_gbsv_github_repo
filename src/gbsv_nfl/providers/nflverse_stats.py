"""Immutable nflverse team-week stats for leakage-safe EPA features."""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime
from typing import Any, cast

import httpx

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.features.models import TeamGameStats
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

PROVIDER = "nflverse_stats"
STATS_RELEASE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/stats_team/"
    "stats_team_week_{season}.csv"
)
REQUIRED_COLUMNS = (
    "season",
    "week",
    "team",
    "opponent_team",
    "game_id",
    "passing_epa",
    "rushing_epa",
)


class NflverseTeamWeekStats:
    def __init__(
        self,
        raw_store: RawObjectStore,
        *,
        client: httpx.Client | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._raw_store = raw_store
        self._client = client or create_resilient_instrumented_client(
            timeout=timeout_seconds,
            max_retries=3,
            follow_redirects=True,
            headers={"User-Agent": "gbsv-nfl-stats-ingestion/0.1"},
        )

    def fetch(self, season: int) -> tuple[TeamGameStats, ...]:
        if season < 1999:
            raise ValueError("nflverse team-week EPA is documented from 1999")
        retrieved_at = datetime.now(UTC)
        url = STATS_RELEASE_URL.format(season=season)
        response = self._client.get(url)
        response.raise_for_status()
        payload = response.content
        self._raw_store.persist_bytes(PROVIDER, payload, retrieved_at, suffix=".csv")
        return normalize_team_week_csv(payload, season=season)


def normalize_team_week_csv(csv_payload: bytes, *, season: int) -> tuple[TeamGameStats, ...]:
    text = csv_payload.decode("utf-8-sig", errors="strict")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    columns = tuple(reader.fieldnames or ())
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"nflverse team-week schema missing columns: {missing}")
    offense: dict[tuple[str, str], float] = {}
    pending: list[dict[str, Any]] = []
    for row in reader:
        if _parse_int(row, "season") != season:
            continue
        try:
            team = resolve_team(_required(row, "team"))
            opponent = resolve_team(_required(row, "opponent_team"))
        except ValueError:
            continue
        off_epa = _sum_optional_floats(row, "passing_epa", "rushing_epa")
        if off_epa is None:
            continue
        game_id = _required(row, "game_id")
        offense[(game_id, team.team_id)] = off_epa
        pending.append(
            {
                "game_id": game_id,
                "season": season,
                "week": _parse_int(row, "week"),
                "team_id": team.team_id,
                "opponent_id": opponent.team_id,
                "off_epa": off_epa,
                "passing_cpoe": _optional_float(row, "passing_cpoe"),
                "off_passing_epa": _optional_float(row, "passing_epa"),
                "off_rushing_epa": _optional_float(row, "rushing_epa"),
                "giveaways": _sum_optional_floats(
                    row, "passing_interceptions", "fumbles_lost_total"
                ),
            }
        )
    # Per-(game, team) offensive detail so each team's defensive mirror can be
    # filled from its opponent's offensive row (same leakage-safe game).
    offense_detail = {
        (cast(str, item["game_id"]), cast(str, item["team_id"])): item for item in pending
    }
    records = []
    for item in pending:
        allowed = offense.get((cast(str, item["game_id"]), cast(str, item["opponent_id"])))
        if allowed is None:
            continue
        opponent_offense = offense_detail.get(
            (cast(str, item["game_id"]), cast(str, item["opponent_id"]))
        )
        records.append(
            TeamGameStats(
                game_id=cast(str, item["game_id"]),
                season=cast(int, item["season"]),
                week=cast(int, item["week"]),
                team_id=cast(str, item["team_id"]),
                off_epa=cast(float, item["off_epa"]),
                def_epa=allowed,
                passing_cpoe=cast(float | None, item["passing_cpoe"]),
                off_passing_epa=cast(float | None, item["off_passing_epa"]),
                off_rushing_epa=cast(float | None, item["off_rushing_epa"]),
                def_passing_epa=(
                    None
                    if opponent_offense is None
                    else cast(float | None, opponent_offense["off_passing_epa"])
                ),
                def_rushing_epa=(
                    None
                    if opponent_offense is None
                    else cast(float | None, opponent_offense["off_rushing_epa"])
                ),
                giveaways=cast(float | None, item["giveaways"]),
                takeaways=(
                    None
                    if opponent_offense is None
                    else cast(float | None, opponent_offense["giveaways"])
                ),
            )
        )
    return tuple(records)


def _required(row: dict[str, str | None], field: str) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise ValueError(f"nflverse team-week field {field!r} is required")
    return value


def _parse_int(row: dict[str, str | None], field: str) -> int:
    return int(_required(row, field))


def _sum_optional_floats(row: dict[str, str | None], *fields: str) -> float | None:
    total = 0.0
    found = False
    for field in fields:
        raw = (row.get(field) or "").strip()
        if not raw:
            continue
        total += float(raw)
        found = True
    return total if found else None


def _optional_float(row: dict[str, str | None], field: str) -> float | None:
    raw = (row.get(field) or "").strip()
    if not raw:
        return None
    return float(raw)
