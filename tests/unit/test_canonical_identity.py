from datetime import UTC, datetime

import pytest

from gbsv_nfl.canonical.events import canonical_game_id, canonical_scheduled_game_id
from gbsv_nfl.canonical.identities import (
    canonical_named_identity,
    canonical_optional_text_token,
    canonical_text_token,
)
from gbsv_nfl.canonical.teams import NFL_TEAMS, resolve_team


def test_exactly_32_current_franchises_are_canonical() -> None:
    assert len(NFL_TEAMS) == 32
    assert len({team.team_id for team in NFL_TEAMS}) == 32


def test_historical_alias_resolves_to_franchise_identity() -> None:
    assert resolve_team("Oakland Raiders").team_id == "LV"
    assert resolve_team("OAK").team_id == "LV"
    assert resolve_team("SD").team_id == "LAC"
    assert resolve_team("STL").team_id == "LAR"
    assert resolve_team("Washington Football Team").team_id == "WAS"


def test_canonical_game_id_is_provider_independent_and_deterministic() -> None:
    kickoff = datetime(2026, 9, 11, 0, 20, tzinfo=UTC)
    first = canonical_game_id("Philadelphia Eagles", "Dallas Cowboys", kickoff)
    second = canonical_game_id("PHI", "DAL", kickoff)
    assert first == second
    assert first.startswith("nfl-")


def test_unknown_alias_is_quarantined_not_guessed() -> None:
    with pytest.raises(ValueError, match="unknown NFL team alias"):
        resolve_team("New York")


def test_naive_kickoff_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        canonical_game_id("Philadelphia Eagles", "Dallas Cowboys", datetime(2026, 9, 11))


def test_same_team_game_is_rejected() -> None:
    with pytest.raises(ValueError, match="must differ"):
        canonical_game_id("Philadelphia Eagles", "PHI", datetime(2026, 9, 11, tzinfo=UTC))


def test_scheduled_game_identity_survives_reschedule() -> None:
    first = canonical_scheduled_game_id(
        season=2026,
        season_type="REG",
        week=4,
        home_team="PHI",
        away_team="DAL",
    )
    after_kickoff_change = canonical_scheduled_game_id(
        season=2026,
        season_type="REG",
        week=4,
        home_team="Philadelphia Eagles",
        away_team="Dallas Cowboys",
    )
    assert first == after_kickoff_change


def test_canonical_text_token_collapses_formatting_noise() -> None:
    assert canonical_text_token(" Clete   Blakeman ") == "clete blakeman"
    assert canonical_text_token("CLETE-BLAKEMAN") == "clete blakeman"
    assert canonical_optional_text_token("   ") is None


def test_canonical_named_identity_is_deterministic() -> None:
    first = canonical_named_identity("referee", "Clete Blakeman")
    second = canonical_named_identity("referee", " clete-blakeman ")
    assert first == second
