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


def canonical_scheduled_game_id(
    *,
    season: int,
    season_type: str,
    week: int,
    home_team: str,
    away_team: str,
) -> str:
    """Build a provider-independent identity that remains stable after a kickoff change."""
    if season < 1920:
        raise ValueError("season must be a valid NFL season")
    if week < 1:
        raise ValueError("week must be positive")
    if not season_type:
        raise ValueError("season_type is required")
    home = resolve_team(home_team)
    away = resolve_team(away_team)
    if home == away:
        raise ValueError("home and away teams must differ")
    identity = f"nfl|{season}|{season_type.upper()}|{week}|{away.team_id}|{home.team_id}"
    return f"nfl-{uuid5(NAMESPACE_URL, identity)}"
