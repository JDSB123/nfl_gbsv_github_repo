"""Provider-independent canonical NFL event identity."""

from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from gbsv_nfl.canonical.teams import resolve_team


def canonical_game_id(home_team: str, away_team: str, scheduled_start_utc: datetime) -> str:
    if scheduled_start_utc.utcoffset() is None:
        raise ValueError("scheduled start must be timezone-aware")
    scheduled_start_utc = scheduled_start_utc.astimezone(UTC)
    home = resolve_team(home_team)
    away = resolve_team(away_team)
    if home == away:
        raise ValueError("home and away teams must differ")
    identity = f"nfl|{scheduled_start_utc.isoformat()}|{away.team_id}|{home.team_id}"
    return f"nfl-{uuid5(NAMESPACE_URL, identity)}"
