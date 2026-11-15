"""Manual, versioned QB starter confirmations for the live board.

A reviewed entry in ``config/qb_starter_overrides.json`` confirms one team's
game-day starter for one game. A valid, unexpired entry counts as external
starter confirmation for that team only: it clears that team's QB-conflict
blocker and prices the game with the named starter's projection inputs. It
never clears weather, stale-quote, or other teams' QB blockers. Expired,
malformed, or mismatched entries are ignored and logged; a bad file never
breaks the board.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = "qb-starter-overrides-v1"
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "qb_starter_overrides.json"
_LOG = logging.getLogger(__name__)
_REQUIRED = ("season", "week", "game_id", "team", "starter", "source", "set_by", "expires_at")


@dataclass(frozen=True, slots=True)
class StarterOverride:
    season: int
    week: int
    game_id: str
    team: str
    starter: str
    source: str
    set_by: str
    expires_at: datetime
    player_id: str | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "starter": self.starter,
            "player_id": self.player_id,
            "source": self.source,
            "set_by": self.set_by,
            "expires_at": self.expires_at.isoformat(),
        }


def _parse(raw: Any) -> StarterOverride | None:
    if not isinstance(raw, dict) or any(raw.get(key) in (None, "") for key in _REQUIRED):
        return None
    season, week = raw["season"], raw["week"]
    if not isinstance(season, int) or not isinstance(week, int):
        return None
    expires = datetime.fromisoformat(str(raw["expires_at"]))
    if expires.tzinfo is None:
        return None
    player_id = raw.get("player_id")
    return StarterOverride(
        season=season,
        week=week,
        game_id=str(raw["game_id"]),
        team=str(raw["team"]).upper(),
        starter=str(raw["starter"]).strip(),
        source=str(raw["source"]),
        set_by=str(raw["set_by"]),
        expires_at=expires.astimezone(UTC),
        player_id=str(player_id) if player_id else None,
    )


def load_starter_overrides(
    now: datetime, path: Path | None = None
) -> dict[tuple[str, str], StarterOverride]:
    """Return unexpired overrides keyed by ``(game_id, team)``. Never raises."""
    path = path or DEFAULT_PATH
    try:
        if not path.is_file():
            return {}
        document = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        _LOG.warning("qb starter overrides ignored: unreadable %s (%s)", path.name, error)
        return {}
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        _LOG.warning("qb starter overrides ignored: schema is not %s", SCHEMA)
        return {}
    entries = document.get("overrides")
    out: dict[tuple[str, str], StarterOverride] = {}
    for index, raw in enumerate(entries if isinstance(entries, list) else []):
        try:
            override = _parse(raw)
        except (TypeError, ValueError):
            override = None
        if override is None:
            _LOG.warning("qb starter override %d ignored: malformed entry", index)
            continue
        if now.astimezone(UTC) >= override.expires_at:
            _LOG.info(
                "qb starter override ignored: expired %s %s %s at %s",
                override.game_id,
                override.team,
                override.starter,
                override.expires_at.isoformat(),
            )
            continue
        key = (override.game_id, override.team)
        if key in out:
            _LOG.warning("qb starter override ignored: duplicate entry for %s %s", *key)
            out.pop(key)
            continue
        out[key] = override
    return out
