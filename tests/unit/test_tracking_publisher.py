"""Tests for board publisher to paper-trading ledger."""

from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.tracking.ledger import BetRecordStore
from gbsv_nfl.tracking.publisher import publish_board_to_ledger


def test_publish_board_to_ledger_records_available_cells(tmp_path: Path) -> None:
    board_payload = {
        "run_id": "20260907T120000Z",
        "season": 2026,
        "generated_at_utc": "2026-09-07T12:00:00Z",
        "games": [
            {
                "game": {
                    "game_id": "2026_01_PHI_SF",
                    "season": 2026,
                    "week": 1,
                    "kickoff_utc": "2026-09-07T20:00:00Z",
                    "home_team_id": "SF",
                    "away_team_id": "PHI",
                },
                "cells": [
                    {
                        "segment": "FG",
                        "market": "spread",
                        "availability": "AVAILABLE",
                        "decision": "PASS",
                        "bookmaker": "pinnacle",
                        "line": -3.5,
                        "american_price": -110,
                        "decimal_price": 1.909,
                        "p_model": 0.55,
                        "model_family": "blend",
                        "edge": 0.0262,
                        "reason": "decision=PASS",
                    },
                    {
                        "segment": "FG",
                        "market": "total",
                        "availability": "UNAVAILABLE",
                        "decision": "UNAVAILABLE",
                        "reason": "no quote available",
                    },
                ],
            }
        ],
    }

    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
    inserted, duplicate = publish_board_to_ledger(board_payload, tmp_path, now_utc=now)

    assert inserted == 2
    assert duplicate == 0

    store = BetRecordStore(tmp_path)
    records = store.all()
    assert len(records) == 2

    available_record = records[0]
    assert available_record.game_id == "2026_01_PHI_SF"
    assert available_record.season == 2026
    assert available_record.segment == "FG"
    assert available_record.market == "spread"
    assert available_record.bookmaker == "pinnacle"
    assert available_record.line == -3.5
    assert available_record.american_price == -110
    assert available_record.model_probability == 0.55
    assert available_record.stake_policy == "PASS"
    assert available_record.block_reason == "decision=PASS"

    unavailable_record = records[1]
    assert unavailable_record.segment == "FG"
    assert unavailable_record.market == "total"
    assert unavailable_record.stake_policy == "NO_BET"
    assert unavailable_record.bookmaker == "N/A"
    assert unavailable_record.block_reason == "no quote available"


def test_publish_board_to_ledger_records_bet_decisions(tmp_path: Path) -> None:
    board_payload = {
        "run_id": "20260907T120000Z",
        "season": 2026,
        "generated_at_utc": "2026-09-07T12:00:00Z",
        "games": [
            {
                "game": {
                    "game_id": "2026_01_PHI_SF",
                    "season": 2026,
                    "week": 1,
                    "kickoff_utc": "2026-09-07T20:00:00Z",
                    "home_team_id": "SF",
                    "away_team_id": "PHI",
                },
                "cells": [
                    {
                        "segment": "FG",
                        "market": "spread",
                        "availability": "AVAILABLE",
                        "decision": "BET",
                        "bookmaker": "pinnacle",
                        "line": -3.5,
                        "american_price": -110,
                        "decimal_price": 1.909,
                        "p_model": 0.58,
                        "model_family": "blend",
                        "edge": 0.0562,
                    }
                ],
            }
        ],
    }

    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
    inserted, _duplicate = publish_board_to_ledger(board_payload, tmp_path, now_utc=now)

    assert inserted == 1
    store = BetRecordStore(tmp_path)
    record = store.all()[0]
    assert record.stake_policy == "BET"
    assert record.stake_type == "paper"
    assert record.stake_amount is None
    assert record.block_reason is None


def test_publish_board_to_ledger_records_lean_decisions(tmp_path: Path) -> None:
    board_payload = {
        "run_id": "20260907T120000Z",
        "season": 2026,
        "generated_at_utc": "2026-09-07T12:00:00Z",
        "games": [
            {
                "game": {
                    "game_id": "2026_01_PHI_SF",
                    "season": 2026,
                    "week": 1,
                    "kickoff_utc": "2026-09-07T20:00:00Z",
                    "home_team_id": "SF",
                    "away_team_id": "PHI",
                },
                "cells": [
                    {
                        "segment": "FG",
                        "market": "spread",
                        "availability": "AVAILABLE",
                        "decision": "LEAN",
                        "bookmaker": "pinnacle",
                        "line": -3.5,
                        "american_price": -110,
                        "p_model": 0.545,
                        "model_family": "blend",
                        "edge": 0.0212,
                    }
                ],
            }
        ],
    }

    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
    inserted, _duplicate = publish_board_to_ledger(board_payload, tmp_path, now_utc=now)

    assert inserted == 1
    store = BetRecordStore(tmp_path)
    record = store.all()[0]
    assert record.stake_policy == "PASS"
    assert record.block_reason == "LEAN (tracking only)"


def test_publish_board_to_ledger_deduplicates_on_republish(tmp_path: Path) -> None:
    board_payload = {
        "run_id": "20260907T120000Z",
        "season": 2026,
        "generated_at_utc": "2026-09-07T12:00:00Z",
        "games": [
            {
                "game": {
                    "game_id": "2026_01_PHI_SF",
                    "season": 2026,
                    "week": 1,
                    "kickoff_utc": "2026-09-07T20:00:00Z",
                    "home_team_id": "SF",
                    "away_team_id": "PHI",
                },
                "cells": [
                    {
                        "segment": "FG",
                        "market": "spread",
                        "availability": "AVAILABLE",
                        "decision": "PASS",
                        "bookmaker": "pinnacle",
                        "line": -3.5,
                        "american_price": -110,
                        "p_model": 0.55,
                        "model_family": "blend",
                    }
                ],
            }
        ],
    }

    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
    inserted_1, duplicate_1 = publish_board_to_ledger(board_payload, tmp_path, now_utc=now)
    inserted_2, duplicate_2 = publish_board_to_ledger(board_payload, tmp_path, now_utc=now)

    assert inserted_1 == 1
    assert duplicate_1 == 0
    assert inserted_2 == 0
    assert duplicate_2 == 1

    store = BetRecordStore(tmp_path)
    assert len(store.all()) == 1


def test_publish_board_to_ledger_concurrent_safety(tmp_path: Path) -> None:
    """Test that concurrent publishes don't double-record (idempotent via bet_id)."""
    import threading

    board_payload = {
        "run_id": "20260907T120000Z",
        "season": 2026,
        "generated_at_utc": "2026-09-07T12:00:00Z",
        "games": [
            {
                "game": {
                    "game_id": "2026_01_PHI_SF",
                    "season": 2026,
                    "week": 1,
                    "kickoff_utc": "2026-09-07T20:00:00Z",
                    "home_team_id": "SF",
                    "away_team_id": "PHI",
                },
                "cells": [
                    {
                        "segment": "FG",
                        "market": "spread",
                        "availability": "AVAILABLE",
                        "decision": "PASS",
                        "bookmaker": "pinnacle",
                        "line": -3.5,
                        "american_price": -110,
                    }
                ],
            }
        ],
    }

    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)

    results = []

    def publish_thread() -> None:
        result = publish_board_to_ledger(board_payload, tmp_path, now_utc=now)
        results.append(result)

    threads = [threading.Thread(target=publish_thread) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_inserted = sum(r[0] for r in results)
    total_duplicate = sum(r[1] for r in results)

    assert total_inserted == 1
    assert total_duplicate >= 1

    store = BetRecordStore(tmp_path)
    assert len(store.all()) == 1


def test_publish_board_to_ledger_records_unavailable_cells(tmp_path: Path) -> None:
    board_payload = {
        "run_id": "20260907T120000Z",
        "season": 2026,
        "generated_at_utc": "2026-09-07T12:00:00Z",
        "games": [
            {
                "game": {
                    "game_id": "2026_01_PHI_SF",
                    "season": 2026,
                    "week": 1,
                    "kickoff_utc": "2026-09-07T20:00:00Z",
                    "home_team_id": "SF",
                    "away_team_id": "PHI",
                },
                "cells": [
                    {
                        "segment": "FG",
                        "market": "spread",
                        "availability": "UNAVAILABLE",
                        "decision": "UNAVAILABLE",
                        "reason": "no quote available",
                    },
                    {
                        "segment": "FG",
                        "market": "total",
                        "availability": "UNKNOWN",
                        "decision": "PASS",
                        "reason": "provider unavailable",
                    },
                ],
            }
        ],
    }

    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
    inserted, duplicate = publish_board_to_ledger(board_payload, tmp_path, now_utc=now)

    assert inserted == 2
    assert duplicate == 0

    store = BetRecordStore(tmp_path)
    records = store.all()
    assert len(records) == 2
    assert all(r.stake_policy == "NO_BET" for r in records)
    assert all(r.bookmaker == "N/A" for r in records)
    assert records[0].block_reason == "no quote available"
    assert records[1].block_reason == "provider unavailable"
