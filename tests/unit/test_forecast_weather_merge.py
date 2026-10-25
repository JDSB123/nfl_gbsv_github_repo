"""Regression tests for partial-worker forecast snapshot replacement."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.pipeline.forecast_weather import SNAPSHOT_NAME, load_snapshot, pick_forecast

NOW = datetime(2026, 10, 25, 16, tzinfo=UTC)
KICK = NOW + timedelta(hours=3)


def _row(venue: str, wind: float, age_hours: float = 1) -> dict[str, Any]:
    return {
        "venue_id": venue, "observed_at_utc": KICK.isoformat(),
        "ingested_at_utc": (NOW - timedelta(hours=age_hours)).isoformat(),
        "temp": 55.0, "wind": wind,
    }


def _payload(generated: datetime, rows: list[dict[str, Any]]) -> bytes:
    return json.dumps({"generated_at_utc": generated.isoformat(), "observations": rows}).encode()


def _write(root: Path, day: str, generated: datetime, rows: list[dict[str, Any]]) -> None:
    path = root / "pipeline" / day / SNAPSHOT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_payload(generated, rows))


def test_partial_new_snapshot_keeps_other_venue(tmp_path: Path) -> None:
    _write(tmp_path, "2026-10-24", NOW - timedelta(hours=2), [_row("a", 7, 3), _row("b", 9, 3)])
    _write(tmp_path, "2026-10-25", NOW, [_row("a", 13)])
    rows = load_snapshot(tmp_path, NOW)
    a, b = pick_forecast(rows, "a", KICK, NOW), pick_forecast(rows, "b", KICK, NOW)
    assert a is not None and a.wind == 13
    assert b is not None and b.wind == 9
    assert len(rows) == 2


def test_empty_new_snapshot_does_not_erase_forecast(tmp_path: Path) -> None:
    _write(tmp_path, "2026-10-24", NOW - timedelta(hours=2), [_row("a", 7, 3)])
    _write(tmp_path, "2026-10-25", NOW, [])
    pick = pick_forecast(load_snapshot(tmp_path, NOW), "a", KICK, NOW)
    assert pick is not None and pick.wind == 7


def test_newer_file_with_older_ingestion_does_not_replace_newer_observation(tmp_path: Path) -> None:
    _write(tmp_path, "2026-10-24", NOW - timedelta(minutes=30), [_row("a", 13, 1)])
    _write(tmp_path, "2026-10-25", NOW, [_row("a", 7, 3)])
    pick = pick_forecast(load_snapshot(tmp_path, NOW), "a", KICK, NOW)
    assert pick is not None and pick.wind == 13


def test_future_ingestion_is_excluded_without_erasing_previous_row(tmp_path: Path) -> None:
    _write(tmp_path, "2026-10-24", NOW - timedelta(hours=2), [_row("a", 7, 3)])
    _write(tmp_path, "2026-10-25", NOW, [_row("a", 30, -1)])
    pick = pick_forecast(load_snapshot(tmp_path, NOW), "a", KICK, NOW)
    assert pick is not None and pick.wind == 7


def test_future_snapshot_remains_excluded(tmp_path: Path) -> None:
    _write(tmp_path, "2026-10-24", NOW - timedelta(hours=2), [_row("a", 7, 3)])
    _write(tmp_path, "2026-10-25", NOW + timedelta(hours=1), [_row("a", 30)])
    pick = pick_forecast(load_snapshot(tmp_path, NOW), "a", KICK, NOW)
    assert pick is not None and pick.wind == 7


class _Blob:
    def download_blob(self, name: str) -> bytes | None:
        if name == f"pipeline/2026-10-25/{SNAPSHOT_NAME}":
            return _payload(NOW, [_row("a", 13)])
        return None


def test_blob_partial_snapshot_merges_with_local(tmp_path: Path) -> None:
    _write(tmp_path, "2026-10-24", NOW - timedelta(hours=2), [_row("a", 7, 3), _row("b", 9, 3)])
    rows = load_snapshot(tmp_path, NOW, _Blob())
    assert len(rows) == 2
    pick = pick_forecast(rows, "b", KICK, NOW)
    assert pick is not None and pick.wind == 9
    assert pick_forecast(rows, "absent", KICK, NOW) is None
    assert pick_forecast(rows, "b", KICK, KICK) is None
    assert pick_forecast(rows, "b", KICK + timedelta(days=8), NOW) is None
