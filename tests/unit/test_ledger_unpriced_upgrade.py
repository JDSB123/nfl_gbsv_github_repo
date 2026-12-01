"""Unpriced first entries upgrade to the first priced publication; fires freeze with the entry.

SYNTHETIC TEST-ONLY boards and ledger rows.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.tracking.ledger import BetRecordStore, is_priced
from gbsv_nfl.tracking.publisher import publish_board_to_ledger

KICK = datetime(2026, 12, 7, 18, 0, tzinfo=UTC)


def _board(
    *, priced: bool, line: float = -3.0, fire: dict[str, Any] | None = None
) -> dict[str, Any]:
    cell: dict[str, Any] = {"segment": "FG", "market": "spread", "decision": "PASS"}
    if priced:
        cell.update(
            availability="AVAILABLE",
            bookmaker="pinnacle",
            line=line,
            american_price=-110,
            opposite_american_price=-110,
            selection_side="home",
        )
    else:
        cell.update(availability="UNAVAILABLE", reason="no quote yet")
    preview: dict[str, Any] = {"predicted_margin": 4.5, "predicted_total": 44.0}
    if fire is not None:
        preview["fire_ratings"] = {"spread": fire}
    return {
        "games": [
            {
                "game": {
                    "game_id": "g1",
                    "season": 2026,
                    "week": 14,
                    "home_team_id": "HOM",
                    "away_team_id": "AWY",
                    "kickoff_utc": KICK.isoformat(),
                },
                "preview": preview,
                "cells": [cell],
            }
        ]
    }


FIRE = {"rating": 3, "side": "home_cover", "edge_prob": 0.04, "status": "FIRE"}


def test_unpriced_first_entry_upgrades_to_first_priced_publish(tmp_path: Path) -> None:
    t0 = KICK - timedelta(days=12)
    t1 = KICK - timedelta(days=9)
    t2 = KICK - timedelta(days=8)
    assert publish_board_to_ledger(_board(priced=False), tmp_path, now_utc=t0) == (1, 0)
    (first,) = BetRecordStore(tmp_path).all()
    assert not is_priced(first) and first.entry_fire == {}

    publish_board_to_ledger(_board(priced=True, fire=FIRE), tmp_path, now_utc=t1)
    (row,) = BetRecordStore(tmp_path).all()
    assert is_priced(row)
    assert row.published_at_utc == t1 and row.line == -3.0
    assert row.unpriced_first_seen_at_utc == t0
    assert row.unpriced_first_record is not None
    assert row.unpriced_first_record["bookmaker"] == "N/A"  # original observation kept
    assert row.entry_fire is not None and row.entry_fire["rating"] == 3
    assert row.entry_fire["side"] == "home"

    # Now priced: frozen. A later publish only refreshes the close, never the entry.
    publish_board_to_ledger(_board(priced=True, line=-4.5), tmp_path, now_utc=t2)
    (again,) = BetRecordStore(tmp_path).all()
    assert again.published_at_utc == t1 and again.line == -3.0
    with sqlite3.connect(BetRecordStore(tmp_path).local_path) as conn:
        (published_date,) = conn.execute("SELECT published_date FROM bet_records").fetchone()
    assert published_date == t1.date().isoformat()


def test_post_kickoff_price_never_upgrades(tmp_path: Path) -> None:
    publish_board_to_ledger(_board(priced=False), tmp_path, now_utc=KICK - timedelta(days=3))
    publish_board_to_ledger(_board(priced=True), tmp_path, now_utc=KICK + timedelta(minutes=5))
    (row,) = BetRecordStore(tmp_path).all()
    assert not is_priced(row) and row.unpriced_first_seen_at_utc is None


def test_graded_unpriced_entry_is_left_alone(tmp_path: Path) -> None:
    t0 = KICK - timedelta(days=3)
    publish_board_to_ledger(_board(priced=False), tmp_path, now_utc=t0)
    store = BetRecordStore(tmp_path)
    with sqlite3.connect(store.local_path) as conn:
        (raw,) = conn.execute("SELECT record_json FROM bet_records").fetchone()
        data = json.loads(raw)
        data["result"] = "loss"
        conn.execute("UPDATE bet_records SET record_json = ?", (json.dumps(data),))
    publish_board_to_ledger(_board(priced=True), tmp_path, now_utc=t0 + timedelta(hours=1))
    (row,) = BetRecordStore(tmp_path).all()
    assert not is_priced(row) and row.result == "loss"


def test_priced_first_entry_records_the_board_fire(tmp_path: Path) -> None:
    t0 = KICK - timedelta(days=2)
    publish_board_to_ledger(_board(priced=True, fire=FIRE), tmp_path, now_utc=t0)
    (row,) = BetRecordStore(tmp_path).all()
    assert row.entry_fire is not None
    assert row.entry_fire["rating"] == 3 and row.entry_fire["edge_prob"] == 0.04
    assert row.entry_fire["predicted_margin"] == 4.5
    assert row.unpriced_first_seen_at_utc is None
    # The round trip through JSON keeps the new fields.
    assert type(row).from_dict(row.to_dict()) == row
