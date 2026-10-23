"""Serving-time quote gate names the failing check, and card/board quote parity."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.evaluation.snapshot_serving import serve_pick_card

NOW = datetime(2026, 10, 22, 22, 45, tzinfo=UTC)


def _card(quote: str | None) -> dict[str, Any]:
    return {
        "snapshot_generated_at_utc": (NOW - timedelta(minutes=2)).isoformat(),
        "quote_window": {"max_quote_age_hours": 8},
        "games": [
            {
                "game_id": "g",
                "segment": "FG",
                "market": "spread",
                "kickoff_utc": (NOW + timedelta(hours=1, minutes=30)).isoformat(),
                "market_quote_asof_utc": quote,
                "decision": "PASS",
            }
        ],
    }


def _reasons(quote: str | None) -> list[str]:
    out = serve_pick_card(_card(quote), NOW, max_snapshot_age_seconds=2700)
    reasons: list[str] = out["games"][0]["serving_block_reasons"]
    return reasons


def test_fresh_quote_is_servable() -> None:
    assert _reasons((NOW - timedelta(minutes=45)).isoformat()) == []


def test_missing_stale_and_future_have_distinct_reasons() -> None:
    assert _reasons(None) == ["two-sided market quote is missing"]
    assert _reasons((NOW - timedelta(hours=9)).isoformat()) == [
        "two-sided market quote is stale (older than 8h)"
    ]
    assert _reasons((NOW + timedelta(minutes=5)).isoformat()) == [
        "two-sided market quote is future-dated"
    ]


def test_naive_quote_timestamp_is_missing_not_misread() -> None:
    # A naive stamp has no zone; it is never guessed as UTC or Central.
    assert _reasons("2026-10-22T16:00:00") == ["two-sided market quote is missing"]


def test_central_offset_quote_is_converted_not_rejected() -> None:
    central = (NOW - timedelta(minutes=30)).astimezone(
        __import__("zoneinfo").ZoneInfo("America/Chicago")
    )
    assert _reasons(central.isoformat()) == []
