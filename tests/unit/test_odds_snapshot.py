from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest

from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.ingestion.odds_snapshot import (
    _documented_returned_market_keys,
    _match_event_to_schedule,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def _schedule_record() -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 0, 15, tzinfo=UTC),
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


def test_market_request_uses_only_documented_returned_keys() -> None:
    payload = {
        "bookmakers": [
            {
                "markets": [
                    {"key": "h2h"},
                    {"key": "spreads_q1"},
                    {"key": "team_totals_h1"},
                    {"key": "player_pass_yds"},
                ]
            }
        ]
    }

    assert _documented_returned_market_keys(payload) == (
        "spreads_q1",
        "team_totals_h1",
        "h2h",
    )


def test_event_match_requires_canonical_teams_and_kickoff_tolerance() -> None:
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T00:20:00Z",
    }

    assert _match_event_to_schedule(event, (_schedule_record(),)).game.game_id == "game-1"


def test_event_match_rejects_ambiguous_or_distant_kickoff() -> None:
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T00:30:01Z",
    }

    with pytest.raises(ValueError, match="exactly one"):
        _match_event_to_schedule(event, (_schedule_record(),))
