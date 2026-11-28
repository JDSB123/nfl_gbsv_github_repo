"""Parse every bet365 (BetsAPI prematch) player-prop market into a per-game quote table.

BetsAPI serves bet365 props only as the latest prematch snapshot for roughly 30 days
(no history endpoint), so each capture is archived raw (``raw/provider=betsapi_bet365_
prematch``, content-addressed, never deleted) and parsed here into
``props/bet365/quotes/{game_id}.json`` with the same t24 / t6 / close slots and the same
``lines[market][player][side][point] = {"bet365": american}`` shape the prop layers read.

Market keys use the Odds API names so the layers can join both books. Ladders ("X+",
header ``"X"``) become an implied Over at ``X - 0.5``; yes/no markets ("To Record a Sack",
anytime TD) become Over 0.5. Each line carries ``kind`` = ``ou`` | ``ladder`` | ``yes``.
Research/shadow only: never a model input.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from gbsv_nfl.props import solo_tackles_under as solo
from gbsv_nfl.props.bet365_tackles import match_record
from gbsv_nfl.props.rec_yds_over import _Store, to_american

BOOK = "bet365"
PREFIX = "props/bet365/quotes"

# bet365 group -> {bet365 market key (ladder or *_o_u): Odds API market key}
MARKETS: dict[str, dict[str, str]] = {
    "passing": {
        "passing_yards": "player_pass_yds",
        "passing_touchdowns": "player_pass_tds",
        "passing_attempts": "player_pass_attempts",
        "passing_completions": "player_pass_completions",
        "interceptions": "player_pass_interceptions",
        "longest_pass_completion": "player_pass_longest_completion",
        "passing_and_rushing_yards": "player_pass_rush_yds",
    },
    "rushing": {
        "rushing_yards": "player_rush_yds",
        "rushing_attempts": "player_rush_attempts",
        "longest_rush": "player_rush_longest",
        "rushing_and_receiving_yards": "player_rush_reception_yds",
    },
    "receiving": {
        "receiving_yards": "player_reception_yds",
        "receptions": "player_receptions",
        "longest_reception": "player_reception_longest",
    },
    "d_st": {
        "player_tackles": "player_solo_tackles",
        "tackles_and_assists": "player_tackles_assists",
        "player_assists": "player_assists",
        "player_defensive_interceptions": "player_defensive_interceptions",
        "to_record_a_sack": "player_sacks",
        "kicking_points": "player_kicking_points",
    },
    "td_scorer": {"touchdown_scorers": "player_anytime_td"},
}


def _parse_odd(o: dict[str, Any], market: str) -> tuple[str, float, str] | None:
    """(side, point, kind) for one bet365 selection, or None when not a player O/U."""
    header = str(o.get("header") or "").strip()
    if header in ("Over", "Under"):
        try:
            return header, float(o["handicap"]), "ou"
        except (KeyError, TypeError, ValueError):
            return None
    if header in ("Yes", "Anytime"):
        return "Over", 0.5, "yes"
    if market == "player_anytime_td":
        return None  # First / Last scorer columns
    try:
        threshold = float(header.rstrip("+"))
    except ValueError:
        return None
    return "Over", threshold - 0.5, "ladder"


def extract_player_props(prematch: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{market: {player: {side: {point: {"bet365": american, "kind": str}}}}}."""
    out: dict[str, dict[str, Any]] = {}
    for result in prematch.get("results") or []:
        for group, markets in MARKETS.items():
            sp = ((result or {}).get(group) or {}).get("sp") or {}
            for b365_key, market in markets.items():
                # The O/U variant wins over the ladder at the same point (two-sided price).
                for key in (b365_key, f"{b365_key}_o_u"):
                    for o in (sp.get(key) or {}).get("odds") or []:
                        if not isinstance(o, dict) or not o.get("name"):
                            continue
                        parsed = _parse_odd(o, market)
                        if parsed is None:
                            continue
                        try:
                            price = float(o["odds"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        if price <= 1.0:
                            continue
                        side, point, kind = parsed
                        out.setdefault(market, {}).setdefault(str(o["name"]), {}).setdefault(
                            side, {}
                        )[str(point)] = {BOOK: to_american(price), "kind": kind}
    return out


def record_quotes(
    store: _Store, record: Any, prematch: dict[str, Any], now: datetime
) -> str | None:
    """Write the snapshot into its t24 / t6 / close slot and log every capture."""
    game = record.game
    hours = (game.scheduled_start_utc - now).total_seconds() / 3600
    if hours <= 0:
        return None
    lines = extract_player_props(prematch)
    if not lines:
        return None
    name = f"{PREFIX}/{game.game_id}.json"
    doc = store.get(name) or {
        "game_id": game.game_id,
        "season": game.season,
        "week": game.week,
        "kickoff_utc": game.scheduled_start_utc.isoformat(),
        "home": game.home_team_id,
        "away": game.away_team_id,
        "book": BOOK,
    }
    doc.setdefault("captures", []).append(
        {"snap_utc": now.isoformat(), "hours_to_kickoff": round(hours, 3), "markets": len(lines)}
    )
    tag = solo.snapshot_tag(doc, hours)
    if tag is not None:
        doc[tag] = {
            "snap_utc": now.isoformat(),
            "hours_to_kickoff": round(hours, 3),
            "lines": lines,
        }
    store.put(name, doc)
    return tag


def quotes_sink(
    records: Sequence[Any], store: _Store | None = None
) -> Callable[[dict[str, Any], dict[str, Any], datetime], None]:
    """BetsAPI capture callback: (event, prematch body, capture time) -> quote table."""
    target = store or _Store()

    def sink(event: dict[str, Any], prematch: dict[str, Any], now: datetime) -> None:
        record = match_record(event, records)
        if record is not None:
            record_quotes(target, record, prematch, now)

    return sink
