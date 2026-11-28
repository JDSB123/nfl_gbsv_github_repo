"""Pregame board lead detects MNF well before the 90-minute pipeline window."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.pipeline.kickoff_windows import (
    KICKOFF_LEAD_TIME_MINUTES,
    PREGAME_BOARD_LEAD_TIME_MINUTES,
    detect_upcoming_kickoff_windows,
)
from gbsv_nfl.storage.raw import RawObjectStore


def _game(kickoff: datetime) -> CanonicalGame:
    return CanonicalGame(
        game_id="nfl-mnf",
        season=2026,
        season_type="REG",
        week=5,
        scheduled_start_utc=kickoff,
        home_team_id="LAR",
        away_team_id="BUF",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 10, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 10, 1, tzinfo=UTC),
    )


def test_pregame_board_lead_finds_mnf_afternoon_while_kickoff_lead_does_not() -> None:
    kickoff = datetime(2026, 10, 13, 0, 15, tzinfo=UTC)  # 7:15 PM CT
    now = datetime(2026, 10, 12, 18, 30, tzinfo=UTC)  # 1:30 PM CT
    assert (kickoff - now) > timedelta(minutes=KICKOFF_LEAD_TIME_MINUTES)
    assert (kickoff - now) < timedelta(minutes=PREGAME_BOARD_LEAD_TIME_MINUTES)

    schedule = SimpleNamespace(records=(SimpleNamespace(game=_game(kickoff)),))
    schedules = MagicMock()
    schedules.fetch.return_value = schedule
    store = MagicMock(spec=RawObjectStore)
    store.root = "/tmp"
    with patch(
        "gbsv_nfl.pipeline.kickoff_windows.NflverseSchedules",
        return_value=schedules,
    ):
        assert detect_upcoming_kickoff_windows(now, 2026, store) == []
        pregame = detect_upcoming_kickoff_windows(
            now,
            2026,
            store,
            lead_time_minutes=PREGAME_BOARD_LEAD_TIME_MINUTES,
        )
    assert len(pregame) == 1
    assert pregame[0].game_ids == ["nfl-mnf"]
