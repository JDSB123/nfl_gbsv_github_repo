"""One ledger row per game/market, with a closing line so CLV is computed."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.tracking.ledger import (
    BetRecord,
    BetRecordStore,
    compute_clv_summary,
    generate_bet_id,
)
from gbsv_nfl.tracking.publisher import publish_board_to_ledger

KICK = datetime(2026, 10, 20, 0, 15, tzinfo=UTC)


def _board(line: float, price: int) -> dict[str, Any]:
    return {
        "games": [
            {
                "game": {
                    "game_id": "g1",
                    "season": 2026,
                    "week": 6,
                    "home_team_id": "SF",
                    "away_team_id": "WAS",
                    "kickoff_utc": KICK.isoformat(),
                },
                "cells": [
                    {
                        "segment": "FG",
                        "market": "total",
                        "availability": "AVAILABLE",
                        "decision": "PASS",
                        "bookmaker": "pinnacle",
                        "line": line,
                        "american_price": price,
                    }
                ],
            }
        ]
    }


def test_bet_id_ignores_publish_time_and_book() -> None:
    a = generate_bet_id("g1", "FG", "total", KICK, "pinnacle")
    b = generate_bet_id("g1", "FG", "total", KICK - timedelta(hours=3), "draftkings")
    assert a == b
    assert a != generate_bet_id("g1", "FG", "spread", KICK, "pinnacle")


def test_repeated_publishes_dedupe_and_attach_close(tmp_path: Path) -> None:
    t0 = KICK - timedelta(hours=6)
    assert publish_board_to_ledger(_board(51.5, -110), tmp_path, now_utc=t0) == (1, 0)
    assert publish_board_to_ledger(
        _board(52.0, -106), tmp_path, now_utc=KICK - timedelta(minutes=20)
    ) == (0, 1)
    # post-kickoff publish never moves the close
    publish_board_to_ledger(_board(54.5, -110), tmp_path, now_utc=KICK + timedelta(minutes=5))

    rows = BetRecordStore(tmp_path).all()
    assert len(rows) == 1
    row = rows[0]
    assert row.line == 51.5  # the bet stays at first publish
    assert row.closing_line == 52.0
    assert row.closing_source == "board_last_publish"
    assert row.clv_points == 0.5
    assert row.clv_probability is not None

    summary = compute_clv_summary(rows)
    assert summary.total_bets == 1 and summary.bets_with_closing == 1
    assert summary.mean_clv_points == 0.5


def _legacy(bet_id: str, published: datetime, closing: float | None) -> BetRecord:
    return BetRecord(
        bet_id=bet_id,
        game_id="g1",
        season=2026,
        week=6,
        home_team_id="SF",
        away_team_id="WAS",
        kickoff_utc=KICK,
        segment="FG",
        market="total",
        published_at_utc=published,
        model_probability=None,
        model_family=None,
        bookmaker="pinnacle",
        line=51.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=None,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason=None,
        closing_bookmaker=None if closing is None else "pinnacle",
        closing_line=closing,
        closing_implied_probability=None if closing is None else 0.5,
    )


def test_summary_collapses_legacy_per_run_rows() -> None:
    rows = (
        _legacy("a", KICK - timedelta(hours=5), None),
        _legacy("b", KICK - timedelta(hours=4), None),
        _legacy("c", KICK - timedelta(hours=1), 52.0),
    )
    summary = compute_clv_summary(rows)
    assert summary.total_bets == 1
    assert summary.bets_with_closing == 1
    assert summary.mean_clv_points == 0.5
