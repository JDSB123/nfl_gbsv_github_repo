from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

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
