"""Manual QB starter overrides: loader validation and board publication."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.pipeline.board import _apply_qb_integrity, _apply_weather_integrity
from gbsv_nfl.pipeline.qb_starter_overrides import (
    DEFAULT_PATH,
    SCHEMA,
    load_starter_overrides,
)

NOW = datetime(2026, 11, 15, 17, tzinfo=UTC)
ENTRY: dict[str, Any] = {
    "season": 2026,
    "week": 10,
    "game_id": "g1",
    "team": "bal",
    "starter": "Jacoby Brissett",
    "player_id": "00-0033119",
    "source": "AP/ESPN",
    "set_by": "Joshua Biering",
    "expires_at": "2026-11-16T23:59:59-06:00",
}


def _write(tmp_path: Path, *entries: dict[str, Any], schema: str = SCHEMA) -> Path:
    path = tmp_path / "qb_starter_overrides.json"
    path.write_text(json.dumps({"schema": schema, "overrides": list(entries)}))
    return path


def test_valid_override_loads_keyed_by_game_and_team(tmp_path: Path) -> None:
    loaded = load_starter_overrides(NOW, _write(tmp_path, ENTRY))
    override = loaded[("g1", "BAL")]
    assert override.starter == "Jacoby Brissett"
    assert override.player_id == "00-0033119"
    assert override.expires_at == datetime(2026, 11, 17, 5, 59, 59, tzinfo=UTC)


def test_expired_override_is_ignored(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    after = datetime(2026, 11, 17, 6, tzinfo=UTC)
    with caplog.at_level("INFO"):
        assert load_starter_overrides(after, _write(tmp_path, ENTRY)) == {}
    assert "expired" in caplog.text


@pytest.mark.parametrize(
    "bad",
    [
        {**ENTRY, "expires_at": "2026-11-16T23:59:59"},  # naive timestamp
        {**ENTRY, "starter": ""},
        {k: v for k, v in ENTRY.items() if k != "source"},
        {**ENTRY, "week": "10"},
    ],
)
def test_malformed_override_is_ignored(tmp_path: Path, bad: dict[str, Any]) -> None:
    assert load_starter_overrides(NOW, _write(tmp_path, bad)) == {}


def test_duplicate_or_wrong_schema_is_ignored(tmp_path: Path) -> None:
    assert load_starter_overrides(NOW, _write(tmp_path, ENTRY, ENTRY)) == {}
    assert load_starter_overrides(NOW, _write(tmp_path, ENTRY, schema="v0")) == {}
    assert load_starter_overrides(NOW, tmp_path / "missing.json") == {}


def test_repo_config_is_valid_and_lists_bal_brissett() -> None:
    document = json.loads(DEFAULT_PATH.read_text())
    assert document["schema"] == SCHEMA
    before_kickoff = datetime(2026, 11, 16, 12, tzinfo=UTC)
    loaded = load_starter_overrides(before_kickoff)
    override = loaded[("nfl-0b71e516-22ac-5549-9b28-43b3c4be4dcf", "BAL")]
    assert override.starter == "Jacoby Brissett"
    assert override.set_by == "Joshua Biering"


def _entry(joint: dict[str, Any]) -> dict[str, Any]:
    return {
        "game": {"kickoff_utc": (NOW + timedelta(hours=4)).isoformat(), "week": 10},
        "prediction": {"components": {"joint": joint}, "weather_input": {}},
        "preview": {
            "best_edge_side": "over",
            "best_edge_prob": 0.09,
            "fire_rating": 1,
            "research_fire_rating": 5,
            "segments": {},
        },
        "cells": [{"edge": 0.09, "expected_value": 0.05, "warnings": []}],
    }


APPLIED = [
    {
        "team": "BAL",
        "starter": "Jacoby Brissett",
        "player_id": "00-0033119",
        "source": "AP/ESPN",
        "set_by": "Joshua Biering",
        "expires_at": "2026-11-17T05:59:59+00:00",
    }
]


def test_applied_override_publishes_fields_and_keeps_fire() -> None:
    entry = _entry(
        {"qb_blockers": [], "qb_source_week": 10, "qb_starter_overrides_applied": APPLIED}
    )
    _apply_qb_integrity(entry)
    preview = entry["preview"]
    assert preview["qb_integrity_status"] != "BLOCKED"
    assert preview["qb_override_applied"] is True
    assert "Jacoby Brissett" in preview["qb_override_source"]
    assert "AP/ESPN" in preview["qb_override_source"]
    assert preview["qb_override_teams"] == ["BAL"]
    assert preview["fire_rating"] == 1
    assert preview["research_fire_rating"] == 5
    assert entry["prediction"]["qb_integrity"]["starter_overrides"] == APPLIED


def test_no_override_publishes_false_and_other_blocks_stand() -> None:
    entry = _entry({"qb_blockers": ["LAC: unavailable QB has no cleared replacement"]})
    _apply_qb_integrity(entry)
    assert entry["preview"]["qb_override_applied"] is False
    assert entry["preview"]["qb_override_source"] is None
    assert entry["preview"]["qb_integrity_status"] == "BLOCKED"
    assert entry["preview"]["research_fire_rating"] is None


def test_weather_block_still_applies_after_override() -> None:
    entry = _entry(
        {"qb_blockers": [], "qb_source_week": 10, "qb_starter_overrides_applied": APPLIED}
    )
    entry["prediction"]["weather_input"] = {"source": None, "temp": None, "wind": None}
    _apply_qb_integrity(entry)
    _apply_weather_integrity(entry, "outdoors", NOW)
    preview = entry["preview"]
    assert preview["qb_override_applied"] is True
    assert preview["weather_integrity_status"] == "BLOCKED"
    assert preview["edge_status"] == "WEATHER_DATA_QUALITY_BLOCK"
    assert preview["fire_rating"] is None
    assert preview["research_fire_rating"] is None
    assert entry["cells"][0]["edge"] is None
