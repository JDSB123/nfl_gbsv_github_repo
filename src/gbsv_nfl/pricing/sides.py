"""Explicit classification of sportsbook quote sides against a canonical game.

Every observation side string is resolved to one of a small set of explicit keys.
Unrecognised sides return ``None`` so callers must decide what to do; nothing is
guessed.
"""

from __future__ import annotations

from typing import Literal

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.markets import Market
from gbsv_nfl.domain.models import OddsObservation

TeamSide = Literal["home", "away"]
Direction = Literal["over", "under"]
SideKey = Literal["home", "away", "over", "under"]


def _normalize_alias(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def team_alias_set(team_id: str) -> frozenset[str]:
    team = resolve_team(team_id)
    return frozenset(
        _normalize_alias(alias)
        for alias in (team.team_id, team.abbreviation, team.full_name, *team.aliases)
    )


def classify_team_side(
    side_text: str,
    *,
    home_team_id: str,
    away_team_id: str,
) -> TeamSide | None:
    """Map a team-named side (optionally ``Team:Direction``) to ``home``/``away``."""
    team_label = _normalize_alias(side_text.split(":", maxsplit=1)[0])
    if not team_label:
        return None
    if team_label in team_alias_set(home_team_id):
        return "home"
    if team_label in team_alias_set(away_team_id):
        return "away"
    return None


def classify_direction(side_text: str) -> Direction | None:
    direction_label = side_text.split(":", maxsplit=1)[-1].strip().lower()
    if direction_label == "over":
        return "over"
    if direction_label == "under":
        return "under"
    return None


def classify_quote_side(
    observation: OddsObservation,
    *,
    home_team_id: str,
    away_team_id: str,
) -> SideKey | None:
    """Return the explicit side key for an observation, or ``None`` if unrecognised.

    - moneyline / spread: ``home`` or ``away`` from the team token.
    - total: ``over`` or ``under``.
    - team totals: ``over``/``under`` only when the team token matches the market's team;
      a home-team-total quote naming the away team is rejected (``None``).
    """
    market = observation.market
    if market in {Market.MONEYLINE, Market.SPREAD}:
        return classify_team_side(
            observation.side, home_team_id=home_team_id, away_team_id=away_team_id
        )
    if market is Market.TOTAL:
        return classify_direction(observation.side)
    if market in {Market.AWAY_TEAM_TOTAL, Market.HOME_TEAM_TOTAL}:
        expected: TeamSide = "away" if market is Market.AWAY_TEAM_TOTAL else "home"
        team_side = classify_team_side(
            observation.side, home_team_id=home_team_id, away_team_id=away_team_id
        )
        if team_side != expected:
            return None
        return classify_direction(observation.side)
    return None
