"""ESPN scoreboard kickoffs used to reconcile stale nflverse kickoff times.

nflverse ``games.csv`` can lag an NFL time change. On 2026-11-21 it still listed JAX@NYG at
1:00 PM ET and PIT@PHI at 4:25 PM ET after the league swapped them, so the Odds API events
(which carried the new times) did not match and both games went unquoted, with weather
pulled for the wrong hour and expiry/pre-kickoff timing keyed to the wrong slot.

``reconcile_kickoffs`` replaces ``scheduled_start_utc`` for a not-yet-final game only when
ESPN lists exactly one game with the same home and away teams in the same season type and
week. Anything else (no ESPN data, no match, two candidates) keeps the nflverse kickoff.
Every change is logged and flagged on the record (``kickoff_reconciled_espn``).
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.models import GameStatus

if TYPE_CHECKING:
    import httpx

    from gbsv_nfl.providers.nflverse import NflverseScheduleRecord

logger = logging.getLogger(__name__)

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
RECONCILED_FLAG = "kickoff_reconciled_espn"
# Only games that have not finished and kick off soon are reconciled.
RECONCILE_LOOKBACK = timedelta(hours=6)
RECONCILE_LOOKAHEAD = timedelta(days=10)
CACHE_TTL_SECONDS = 900.0
# nflverse postseason week -> ESPN (seasontype 3) week. ESPN skips week 4 (Pro Bowl).
_POST_WEEK = {"WC": 1, "DIV": 2, "CON": 3, "SB": 5}

_cache: dict[tuple[int, int, int], tuple[float, tuple[EspnKickoff, ...]]] = {}
_cache_lock = threading.Lock()


@dataclass(frozen=True, slots=True)
class EspnKickoff:
    event_id: str
    home_team_id: str
    away_team_id: str
    kickoff_utc: datetime


def espn_week_key(season: int, season_type: str, week: int | None) -> tuple[int, int, int] | None:
    """(season, ESPN seasontype, ESPN week) for an nflverse game, or None if unmappable."""
    if week is None:
        return None
    st = season_type.upper()
    if st == "REG":
        return (season, 2, week)
    if st in _POST_WEEK:
        return (season, 3, _POST_WEEK[st])
    return None


def parse_scoreboard(payload: Any) -> tuple[EspnKickoff, ...]:
    out: list[EspnKickoff] = []
    events = payload.get("events") if isinstance(payload, dict) else None
    for event in events or []:
        try:
            comp = event["competitions"][0]
            teams = {
                c["homeAway"]: resolve_team(c["team"]["displayName"]).team_id
                for c in comp["competitors"]
            }
            raw = str(event["date"]).replace("Z", "+00:00")
            kickoff = datetime.fromisoformat(raw)
            if kickoff.tzinfo is None:
                continue
            out.append(
                EspnKickoff(
                    event_id=str(event.get("id", "")),
                    home_team_id=teams["home"],
                    away_team_id=teams["away"],
                    kickoff_utc=kickoff.astimezone(UTC),
                )
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            logger.warning("ESPN scoreboard event skipped: %s", error)
    return tuple(out)


def fetch_week_kickoffs(client: httpx.Client, key: tuple[int, int, int]) -> tuple[EspnKickoff, ...]:
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < CACHE_TTL_SECONDS:
            return hit[1]
    season, seasontype, week = key
    response = client.get(
        ESPN_SCOREBOARD_URL,
        params={"seasontype": str(seasontype), "week": str(week), "dates": str(season)},
    )
    response.raise_for_status()
    kickoffs = parse_scoreboard(response.json())
    with _cache_lock:
        _cache[key] = (now, kickoffs)
    return kickoffs


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def reconcile_kickoffs(
    records: Sequence[NflverseScheduleRecord],
    kickoffs_by_week: Mapping[tuple[int, int, int], Iterable[EspnKickoff]],
    *,
    now_utc: datetime,
) -> tuple[NflverseScheduleRecord, ...]:
    """Use ESPN's kickoff where it uniquely identifies the same game in the same week."""
    out: list[NflverseScheduleRecord] = []
    for record in records:
        game = record.game
        key = espn_week_key(game.season, game.season_type, game.week)
        if key is None or key not in kickoffs_by_week or not _in_window(record, now_utc):
            out.append(record)
            continue
        same = [
            k
            for k in kickoffs_by_week[key]
            if k.home_team_id == game.home_team_id and k.away_team_id == game.away_team_id
        ]
        if len(same) != 1 or same[0].kickoff_utc == game.scheduled_start_utc:
            out.append(record)
            continue
        espn = same[0].kickoff_utc
        logger.warning(
            "KICKOFF_RECONCILED: game_id=%s %s@%s nflverse=%s espn=%s (event %s)",
            game.game_id,
            game.away_team_id,
            game.home_team_id,
            game.scheduled_start_utc.isoformat(),
            espn.isoformat(),
            same[0].event_id,
        )
        out.append(
            dataclasses.replace(
                record,
                game=game.model_copy(update={"scheduled_start_utc": espn}),
                venue_observation=dataclasses.replace(
                    record.venue_observation, observed_at_utc=espn
                ),
                source_quality_flags=(*record.source_quality_flags, RECONCILED_FLAG),
            )
        )
    return tuple(out)


def _in_window(record: NflverseScheduleRecord, now: datetime) -> bool:
    kickoff = record.game.scheduled_start_utc
    return (
        record.game.status == GameStatus.SCHEDULED
        and now - RECONCILE_LOOKBACK <= kickoff <= now + RECONCILE_LOOKAHEAD
    )


def reconcile_with_espn(
    records: tuple[NflverseScheduleRecord, ...],
    client: httpx.Client,
    *,
    now_utc: datetime | None = None,
) -> tuple[NflverseScheduleRecord, ...]:
    """Fetch ESPN weeks for upcoming games and reconcile. Fails open: on any ESPN error
    the affected week keeps its nflverse kickoffs (logged)."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    keys = {
        key
        for r in records
        if _in_window(r, now)
        and (key := espn_week_key(r.game.season, r.game.season_type, r.game.week)) is not None
    }
    weeks: dict[tuple[int, int, int], Iterable[EspnKickoff]] = {}
    for key in sorted(keys):
        try:
            weeks[key] = fetch_week_kickoffs(client, key)
        except Exception as error:
            logger.warning("ESPN kickoff check unavailable for %s: %s", key, error)
    if not weeks:
        return records
    return reconcile_kickoffs(records, weeks, now_utc=now)
