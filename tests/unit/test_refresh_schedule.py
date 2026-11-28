"""Daytime refresh slots and post-game retrain (docs/audits/FRESH_BOARD_SCHEDULE_2026-10-22.md)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from gbsv_nfl.pipeline import refresh_schedule as rs
from gbsv_nfl.pipeline import timers


def _rec(kick: datetime, status: str = "scheduled", score: bool = False) -> Any:
    return SimpleNamespace(
        game=SimpleNamespace(scheduled_start_utc=kick, status=status),
        home_score=24 if score else None,
        away_score=17 if score else None,
    )


TNF = datetime(2026, 10, 23, 0, 15, tzinfo=UTC)  # Thu 7:15 PM CT
SUN = datetime(2026, 10, 25, 17, 0, tzinfo=UTC)


def test_game_day_slots_every_two_hours_on_the_hour() -> None:
    recs = [_rec(TNF)]
    keys = [
        rs.refresh_slot(datetime(2026, 10, 22, h, m, tzinfo=UTC), recs, 2026)
        for h in range(24)
        for m in (0, 15, 30, 45)
    ]
    hit = [k for k in keys if k]
    # 08..22 CT on Thursday = 13:00..03:00 UTC; Oct 22 UTC hours 13,15,...,23 -> 6 slots
    assert hit[0] == "refresh:2026:2026-10-22-08"
    assert all(k.endswith(("-08", "-10", "-12", "-14", "-16", "-18")) for k in hit)
    assert len(hit) == 6


def test_slot_never_on_snapshot_minutes() -> None:
    recs = [_rec(TNF)]
    for minute in (10, 15, 40, 45):
        assert rs.refresh_slot(datetime(2026, 10, 22, 15, minute, tzinfo=UTC), recs, 2026) is None


def test_quiet_day_once_at_8_ct() -> None:
    recs = [_rec(SUN)]  # Tue Oct 20: no game today or yesterday
    tue = [rs.refresh_slot(datetime(2026, 10, 20, h, 0, tzinfo=UTC), recs, 2026) for h in range(24)]
    assert [k for k in tue if k] == ["refresh:2026:2026-10-20-08"]


def test_day_after_games_is_game_relevant() -> None:
    fri_noon = datetime(2026, 10, 23, 17, 0, tzinfo=UTC)
    assert rs.is_game_relevant_day(fri_noon, [_rec(TNF)])


def test_postgame_train_after_all_final_and_settled() -> None:
    games = [_rec(TNF, "final", True)]
    assert rs.completed_slate_needing_train(TNF + timedelta(hours=3), games, None) is None
    day = rs.completed_slate_needing_train(TNF + timedelta(hours=5), games, None)
    assert day is not None and day.isoformat() == "2026-10-22"
    trained = TNF + timedelta(hours=6)
    assert rs.completed_slate_needing_train(TNF + timedelta(hours=7), games, trained) is None


def test_postgame_waits_for_every_game_of_the_day() -> None:
    games = [_rec(SUN, "final", True), _rec(SUN + timedelta(hours=3, minutes=25))]
    assert rs.completed_slate_needing_train(SUN + timedelta(hours=8), games, None) is None


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def list_blobs(self) -> list[str]:
        return list(self.blobs)


def test_queue_postgame_train_once_per_slate() -> None:
    c = FakeContainer()
    sched = MagicMock()
    sched.return_value.fetch.return_value.records = [_rec(TNF, "final", True)]
    now = TNF + timedelta(hours=5)
    with (
        patch.object(timers, "NflverseSchedules", sched),
        patch("gbsv_nfl.pipeline.model_artifacts.latest_blob_manifest", return_value=None),
    ):
        first = timers._queue_postgame_train(2026, now, c, MagicMock())
        second = timers._queue_postgame_train(2026, now + timedelta(minutes=15), c, MagicMock())
    assert first is not None and first["mode"] == "train"
    assert second is None
    assert sum(n.startswith("pipeline-requests/v1/pending/") for n in c.blobs) == 1


def test_refresh_slot_runs_predict_window_with_weather_cap() -> None:
    sched = MagicMock()
    sched.return_value.fetch.return_value.records = [_rec(TNF)]
    settings = MagicMock()
    settings.weather_venue_limit = None
    settings.weather_venue_limit_per_run = 10
    now = datetime(2026, 10, 22, 17, 2, tzinfo=UTC)  # 12:02 CT
    with (
        patch.object(timers, "NflverseSchedules", sched),
        patch.object(
            timers, "run_model_pipeline_with_idempotency", return_value={"status": "executed"}
        ) as run,
    ):
        out = timers._run_refresh_slot(settings, 2026, now, FakeContainer(), MagicMock())
    assert out is not None and out["window_key"] == "refresh:2026:2026-10-22-12"
    assert run.call_args.kwargs["window_key"].startswith("refresh:")  # predict, not daily:
    settings.model_copy.assert_called_once_with(update={"weather_venue_limit": 10})


def test_refresh_slot_queues_train_resume_when_bootstrap_train_defers() -> None:
    sched = MagicMock()
    sched.return_value.fetch.return_value.records = [_rec(TNF)]
    settings = MagicMock()
    settings.weather_venue_limit = None
    settings.weather_venue_limit_per_run = 10
    now = datetime(2026, 10, 22, 17, 2, tzinfo=UTC)
    c = FakeContainer()
    deferred = {"status": "deferred", "attempt": 1, "window_key": "refresh:2026:x"}
    with (
        patch.object(timers, "NflverseSchedules", sched),
        patch.object(timers, "run_model_pipeline_with_idempotency", return_value=deferred),
    ):
        out = timers._run_refresh_slot(settings, 2026, now, c, MagicMock())
    assert out is not None and out.get("train_resume_request_id")
    pending = [n for n in c.blobs if n.startswith("pipeline-requests/v1/pending/")]
    assert len(pending) == 1


def test_refresh_slot_does_not_queue_resume_when_completed() -> None:
    sched = MagicMock()
    sched.return_value.fetch.return_value.records = [_rec(TNF)]
    settings = MagicMock()
    settings.weather_venue_limit = None
    settings.weather_venue_limit_per_run = 10
    now = datetime(2026, 10, 22, 17, 2, tzinfo=UTC)
    c = FakeContainer()
    with (
        patch.object(timers, "NflverseSchedules", sched),
        patch.object(
            timers, "run_model_pipeline_with_idempotency", return_value={"status": "executed"}
        ),
    ):
        out = timers._run_refresh_slot(settings, 2026, now, c, MagicMock())
    assert out is not None and "train_resume_request_id" not in out
    assert not [n for n in c.blobs if n.startswith("pipeline-requests/v1/pending/")]
