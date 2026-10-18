"""bet365 (BetsAPI prematch) tackle props as a SHADOW book for the tackle Under layers.

bet365 ``d_st`` markets: "Player Tackles" (solo tackles; lines match DraftKings solo) and
"Tackles and Assists O/U". No 2023-25 bet365 history exists, so these quotes are recorded
next to the Odds API snapshots (``quotes[...]["bet365"]``) for CLV / coverage research only;
they are never used to price or grade picks until validated.
BetsAPI lists bet365 US events with home/away swapped, so games match on the team pair.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.props import solo_tackles_under as solo
from gbsv_nfl.props.rec_yds_over import _Store, to_american

logger = logging.getLogger(__name__)

BOOK = "bet365"
# bet365 d_st market key -> Odds API market key of the layer it shadows
MARKETS = {
    "player_tackles": "player_solo_tackles",
    "tackles_and_assists_o_u": "player_tackles_assists",
}
LAYER_PREFIX = {
    "player_solo_tackles": "props/solo_tackles_under",
    "player_tackles_assists": "props/tackles_assists_under",
}
KICKOFF_TOLERANCE = timedelta(hours=3)


def _team_id(name: Any) -> str | None:
    parts = str(name or "").split()
    try:
        return resolve_team(parts[-1]).team_id if parts else None
    except ValueError:
        return None


def extract_lines(prematch: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{odds-api market: {player: {side: {point: {"bet365": american}}}}} from a prematch body."""
    out: dict[str, dict[str, Any]] = {}
    for result in prematch.get("results") or []:
        sp = ((result or {}).get("d_st") or {}).get("sp") or {}
        for b365_key, market in MARKETS.items():
            for o in (sp.get(b365_key) or {}).get("odds") or []:
                player, side = o.get("name"), o.get("header")
                try:
                    point, price = float(o["handicap"]), float(o["odds"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not player or side not in ("Over", "Under") or price <= 1.0:
                    continue
                out.setdefault(market, {}).setdefault(player, {}).setdefault(side, {})[
                    str(point)
                ] = {BOOK: to_american(price)}
    return out


def match_record(event: dict[str, Any], records: Sequence[Any]) -> Any | None:
    """Schedule record with the same team pair (either orientation) kicking off within 3h."""
    teams = {
        _team_id((event.get("home") or {}).get("name")),
        _team_id((event.get("away") or {}).get("name")),
    }
    if None in teams or len(teams) != 2:
        return None
    try:
        start = datetime.fromtimestamp(int(event.get("time") or 0), UTC)
    except (TypeError, ValueError, OverflowError):
        return None
    for record in records:
        game = record.game
        if {game.home_team_id, game.away_team_id} == teams and abs(
            game.scheduled_start_utc - start
        ) <= KICKOFF_TOLERANCE:
            return record
    return None


def record_shadow(
    store: _Store, record: Any, prematch: dict[str, Any], now: datetime
) -> dict[str, str]:
    """Write bet365 snapshots (t24 / t6 / close slots) into each layer's quotes doc."""
    game = record.game
    hours = (game.scheduled_start_utc - now).total_seconds() / 3600
    written: dict[str, str] = {}
    if hours <= 0:
        return written
    for market, lines in extract_lines(prematch).items():
        name = f"{LAYER_PREFIX[market]}/quotes/{game.game_id}.json"
        doc = store.get(name) or {
            "game_id": game.game_id,
            "season": game.season,
            "week": game.week,
            "kickoff_utc": game.scheduled_start_utc.isoformat(),
            "home": game.home_team_id,
            "away": game.away_team_id,
        }
        shadow = doc.setdefault(BOOK, {})
        tag = solo.snapshot_tag(shadow, hours)
        if tag is None:
            continue
        shadow[tag] = {
            "snap_utc": now.isoformat(),
            "hours_to_kickoff": round(hours, 3),
            "lines": lines,
        }
        store.put(name, doc)
        written[market] = tag
    return written


def shadow_sink(
    records: Sequence[Any],
) -> Callable[[dict[str, Any], dict[str, Any], datetime], None]:
    """BetsAPI capture callback: (event, prematch body, capture time) -> shadow quotes."""
    store = _Store()

    def sink(event: dict[str, Any], prematch: dict[str, Any], now: datetime) -> None:
        record = match_record(event, records)
        if record is not None:
            record_shadow(store, record, prematch, now)

    return sink
