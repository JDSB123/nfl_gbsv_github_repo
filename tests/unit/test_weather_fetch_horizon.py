from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.pipeline.model_pipeline import weather_fetch_candidates

NOW = datetime(2026, 10, 21, 21, 0, tzinfo=UTC)


def _rec(gid: str, hours: float, status: GameStatus = GameStatus.SCHEDULED) -> Any:
    return SimpleNamespace(
        game=SimpleNamespace(
            game_id=gid, status=status, scheduled_start_utc=NOW + timedelta(hours=hours)
        )
    )


def test_only_near_term_scheduled_games_soonest_first() -> None:
    records = [
        _rec("late_season", 24 * 60),
        _rec("sunday", 88),
        _rec("past", -3),
        _rec("tnf", 27),
        _rec("final", 5, GameStatus.FINAL),
        _rec("edge", 24 * 8),
        _rec("beyond", 24 * 8 + 1),
    ]
    got = [r.game.game_id for r in weather_fetch_candidates(records, NOW)]
    assert got == ["tnf", "sunday", "edge"]


def test_full_season_schedule_is_bounded() -> None:
    records = [_rec(f"g{i}", 24 + i * 6) for i in range(220)]
    assert len(weather_fetch_candidates(records, NOW)) <= 30



def test_weather_prioritizes_missing_games_over_repeated_recent_kickoffs() -> None:
    records = [_rec(f"g{i}", i + 2) for i in range(13)]
    fresh = {f"g{i}" for i in range(10)}
    got = weather_fetch_candidates(records, NOW, fresh_game_ids=fresh)
    assert [r.game.game_id for r in got[:3]] == ["g10", "g11", "g12"]
    # With a ten-request quota all previously uncaptured games are visited,
    # instead of re-requesting the same ten earliest kickoff games forever.
    requested = [r.game.game_id for r in got if r.game.game_id not in fresh][:10]
    assert requested == ["g10", "g11", "g12"]


def test_weather_default_order_keeps_nearest_kickoff_first() -> None:
    records = [_rec("later", 40), _rec("sooner", 5)]
    assert [r.game.game_id for r in weather_fetch_candidates(records, NOW)] == [
        "sooner", "later"
    ]
