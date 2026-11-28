from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gbsv_nfl.ingestion.scheduled_odds import pregame_odds_checkpoint

KICK = datetime(2026, 10, 18, 17, 0, tzinfo=UTC)


def _rec(gid: str = "2026_06_X_Y") -> SimpleNamespace:
    return SimpleNamespace(game=SimpleNamespace(scheduled_start_utc=KICK, game_id=gid))


def test_checkpoints_hit_once_on_quarter_hour_grid() -> None:
    hits: list[str] = []
    t = KICK - timedelta(hours=8)
    while t < KICK:
        r = pregame_odds_checkpoint(t, [_rec()])
        if r:
            hits.append(r.split(":")[0])
        t += timedelta(minutes=15)
    assert hits == ["t_minus_6h", "t_minus_90m", "closing"]


def test_no_checkpoint_far_out() -> None:
    assert pregame_odds_checkpoint(KICK - timedelta(hours=30), [_rec()]) is None


def test_function_app_odds_timer_is_hourly() -> None:
    src = Path("function_app.py").read_text()
    assert 'schedule="0 0 * * * *",  # Hourly' in src


def _recs() -> Any:
    return [_rec()]


def test_hourly_pull_fetches_props_in_t6_window() -> None:
    from gbsv_nfl.ingestion.scheduled_odds import _in_props_t6_window

    # 13:00 ET kickoff: the hourly pull at 11:00 UTC is exactly T-6h.
    assert _in_props_t6_window(_recs(), KICK - timedelta(hours=6))
    assert _in_props_t6_window(_recs(), KICK - timedelta(hours=5, minutes=35))
    assert not _in_props_t6_window(_recs(), KICK - timedelta(hours=7))
    assert not _in_props_t6_window(_recs(), KICK - timedelta(hours=5))


def test_t6_window_matches_tackle_fallback_snapshot() -> None:
    from gbsv_nfl.ingestion.scheduled_odds import PROPS_T6_WINDOW_HOURS
    from gbsv_nfl.props.solo_tackles_under import T6_WINDOW_HOURS

    assert PROPS_T6_WINDOW_HOURS == T6_WINDOW_HOURS


def test_t6_checkpoint_hit_is_inside_props_t6_window() -> None:
    from gbsv_nfl.ingestion.scheduled_odds import _in_props_t6_window

    t = KICK - timedelta(hours=8)
    while t < KICK:
        r = pregame_odds_checkpoint(t, [_rec()])
        if r and r.startswith("t_minus_6h"):
            assert _in_props_t6_window(_recs(), t)
        t += timedelta(minutes=15)


def test_forced_odds_capture_waits_for_store_lock() -> None:
    src = Path("function_app.py").read_text()
    assert "FORCED_ODDS_LOCK_WAIT_SECONDS = 180" in src
    assert "lock.acquire(wait=True, wait_timeout_seconds=FORCED_ODDS_LOCK_WAIT_SECONDS)" in src
