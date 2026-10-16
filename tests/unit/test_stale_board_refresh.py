from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

from gbsv_nfl.pipeline import timers


def _container(age: timedelta, now: datetime) -> MagicMock:
    container = MagicMock()
    container.get_blob_client.return_value.get_blob_properties.return_value = SimpleNamespace(
        last_modified=now - age
    )
    return container


def test_latest_board_age_seconds() -> None:
    now = datetime(2026, 10, 16, 12, 0, tzinfo=UTC)
    assert timers._latest_board_age_seconds(_container(timedelta(hours=7), now), now) == 7 * 3600
    assert timers._latest_board_age_seconds(None, now) is None
    broken = MagicMock()
    broken.get_blob_client.side_effect = RuntimeError("boom")
    assert timers._latest_board_age_seconds(broken, now) is None


def _run(age: timedelta) -> tuple[dict[str, Any], MagicMock]:
    now = datetime(2026, 10, 16, 12, 0, tzinfo=UTC)
    settings = SimpleNamespace(gbsv_nfl_data_dir="/tmp/x", store_backend="sql")
    lean = MagicMock(return_value={"status": "executed"})
    with (
        patch.object(timers, "RawObjectStore"),
        patch.object(timers, "_hydrate_live_odds_if_needed", return_value=False),
        patch.object(timers, "detect_upcoming_kickoff_windows", return_value=[]),
        patch.object(timers, "get_daily_pipeline_window", return_value=None),
        patch.object(timers, "_refresh_prediction_board_lean", lean),
    ):
        out = timers.check_and_run_model_pipeline_windows(
            cast(Any, settings), now, _container(age, now)
        )
    return out, lean


def test_stale_board_triggers_lean_refresh() -> None:
    out, lean = _run(timedelta(hours=12))
    lean.assert_called_once()
    assert out["windows"][0]["window_type"] == "stale_board"


def test_fresh_board_does_not_refresh() -> None:
    out, lean = _run(timedelta(hours=1))
    lean.assert_not_called()
    assert out["windows_detected"] == 0
