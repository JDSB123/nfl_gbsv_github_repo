"""Prior-week nflverse injury reports. Same-week reports are unused without a timestamp."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx

from gbsv_nfl.canonical.identities import canonical_provider_identity
from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.telemetry import create_resilient_instrumented_client

PROVIDER = "nflverse_injuries"
INJURIES_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.csv"
)
REQUIRED_COLUMNS = ("season", "week", "team", "position", "report_status")
SKILL_POSITIONS = frozenset({"QB", "RB", "WR", "TE"})
OUT_STATUS = "Out"


@dataclass(frozen=True, slots=True)
class InjuryReportRow:
    season: int
    week: int
    team_id: str
    position: str
    report_status: str
    provider_player_id: str | None = None
    player_id: str | None = None
    full_name: str | None = None


class NflverseInjuries:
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
            headers={"User-Agent": "gbsv-nfl-injury-ingestion/0.1"},
        )

    def fetch(self, season: int) -> tuple[InjuryReportRow, ...]:
        if season < 2009:
            raise ValueError("nflverse injuries are documented from 2009")
        retrieved_at = datetime.now(UTC)
        url = INJURIES_URL.format(season=season)
        response = self._client.get(url)
        response.raise_for_status()
        self._raw_store.persist_bytes(PROVIDER, response.content, retrieved_at, suffix=".csv")
        return normalize_injuries_csv(response.content, season=season)


def normalize_injuries_csv(payload: bytes, *, season: int) -> tuple[InjuryReportRow, ...]:
    text = payload.decode("utf-8-sig", errors="strict")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    columns = tuple(reader.fieldnames or ())
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"nflverse injuries schema missing columns: {missing}")
    records: list[InjuryReportRow] = []
    for row in reader:
        try:
            row_season = int((row.get("season") or "").strip())
            week = int((row.get("week") or "").strip())
            team = resolve_team((row.get("team") or "").strip())
        except (TypeError, ValueError):
            continue
        if row_season != season:
            continue
        status = (row.get("report_status") or "").strip()
        position = (row.get("position") or "").strip().upper()
        provider_player_id = (row.get("gsis_id") or "").strip() or None
        full_name = (row.get("full_name") or "").strip() or None
        if not status or not position:
            continue
        records.append(
            InjuryReportRow(
                season=row_season,
                week=week,
                team_id=team.team_id,
                position=position,
                report_status=status,
                provider_player_id=provider_player_id,
                player_id=(
                    canonical_provider_identity(
                        PROVIDER, "player", provider_player_id
                    )
                    if provider_player_id is not None
                    else None
                ),
                full_name=full_name,
            )
        )
    return tuple(records)


def prior_week_out_counts(
    rows: tuple[InjuryReportRow, ...],
    *,
    team_id: str,
    season: int,
    week: int,
) -> tuple[int | None, int | None]:
    """Skill-position Out count and QB Out flag from the latest strictly prior week."""
    prior = [
        row
        for row in rows
        if row.team_id == team_id
        and (row.season < season or (row.season == season and row.week < week))
    ]
    if not prior:
        return None, None
    latest = max((row.season, row.week) for row in prior)
    snapshot = [
        row for row in prior if (row.season, row.week) == latest and row.report_status == OUT_STATUS
    ]
    skill = sum(1 for row in snapshot if row.position in SKILL_POSITIONS)
    qb = 1 if any(row.position == "QB" for row in snapshot) else 0
    return skill, qb


def prior_week_position_out_count(
    rows: tuple[InjuryReportRow, ...],
    *,
    team_id: str,
    season: int,
    week: int,
    position: str,
) -> int | None:
    """Count Out designations for `position` from the latest strictly prior week."""
    target = position.strip().upper()
    if not target:
        return None
    prior = [
        row
        for row in rows
        if row.team_id == team_id
        and (row.season < season or (row.season == season and row.week < week))
    ]
    if not prior:
        return None
    latest = max((row.season, row.week) for row in prior)
    snapshot = [
        row
        for row in prior
        if (row.season, row.week) == latest
        and row.report_status == OUT_STATUS
        and row.position == target
    ]
    return len(snapshot)


def prior_week_key_player_out_ids(
    rows: tuple[InjuryReportRow, ...],
    *,
    team_id: str,
    season: int,
    week: int,
) -> tuple[str, ...] | None:
    """Canonical IDs for prior-week Out QB/RB/WR/TE players.

    Same-week injury reports are intentionally excluded because nflverse does not expose a
    publication timestamp. Rows without an explicit GSIS ID remain missing rather than
    receiving a name-derived identity.
    """
    prior = [
        row
        for row in rows
        if row.team_id == team_id
        and (row.season < season or (row.season == season and row.week < week))
    ]
    if not prior:
        return None
    latest = max((row.season, row.week) for row in prior)
    return tuple(
        sorted(
            {
                row.player_id
                for row in prior
                if (row.season, row.week) == latest
                and row.report_status == OUT_STATUS
                and row.position in SKILL_POSITIONS
                and row.player_id is not None
            }
        )
    )
