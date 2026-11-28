"""One ledger row per game/market, with a closing line so CLV is computed."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.pricing.odds import american_to_decimal
from gbsv_nfl.tracking.closing import attach_closing_lines
from gbsv_nfl.tracking.ledger import (
    CLV_METHOD,
    GRADING_METHOD,
    BetRecord,
    BetRecordStore,
    compute_clv_summary,
    dedupe_game_market,
    generate_bet_id,
)
from gbsv_nfl.tracking.publisher import publish_board_to_ledger

KICK = datetime(2026, 10, 20, 0, 15, tzinfo=UTC)


def _board(
    line: float,
    price: int,
    *,
    quote_time: datetime,
    book: str = "pinnacle",
    side: str = "over",
    opposite: int | None = -110,
) -> dict[str, Any]:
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
                        "bookmaker": book,
                        "line": line,
                        "american_price": price,
                        "opposite_american_price": opposite,
                        "selection_side": side,
                        "quote_timestamp_utc": quote_time.isoformat(),
                        "provider": "test-only-provider",
                        "quote_provider_event_id": "test-only-event",
                        "quote_observation_id": f"test-only:{book}:{side}:{quote_time}",
                        "quote_raw_payload_ref": f"test-only/raw/{quote_time}",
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
    assert publish_board_to_ledger(_board(51.5, -110, quote_time=t0), tmp_path, now_utc=t0) == (
        1,
        0,
    )
    assert publish_board_to_ledger(
        _board(52.0, -106, quote_time=KICK - timedelta(minutes=25)),
        tmp_path,
        now_utc=KICK - timedelta(minutes=20),
    ) == (0, 1)
    # post-kickoff publish never moves the close
    publish_board_to_ledger(
        _board(54.5, -110, quote_time=KICK - timedelta(minutes=1)),
        tmp_path,
        now_utc=KICK + timedelta(minutes=5),
    )

    rows = BetRecordStore(tmp_path).all()
    assert len(rows) == 1
    row = rows[0]
    assert row.line == 51.5  # the bet stays at first publish
    assert row.closing_line == 52.0
    assert row.closing_source == "board_last_publish"
    assert row.closing_timestamp_utc == KICK - timedelta(minutes=25)
    assert row.clv_points == 0.5
    assert row.clv_probability is None  # A changed line is not comparable probability CLV.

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
    assert summary.bets_with_closing == 0
    assert summary.mean_clv_points is None  # Missing legacy selection identity stays unavailable.
    assert len(rows) == 3  # Summary collapse does not mutate/delete the stored evidence.


def test_board_close_uses_same_line_two_sided_no_vig_probability(tmp_path: Path) -> None:
    opened, closed = KICK - timedelta(hours=6), KICK - timedelta(minutes=25)
    publish_board_to_ledger(_board(51.5, -110, quote_time=opened), tmp_path, now_utc=opened)
    publish_board_to_ledger(
        _board(51.5, -130, quote_time=closed, opposite=110), tmp_path, now_utc=closed
    )
    row = BetRecordStore(tmp_path).all()[0]
    assert row.clv_method == CLV_METHOD
    assert row.clv_probability == pytest.approx((130 / 230) / (130 / 230 + 100 / 210) - 0.5)


@pytest.mark.parametrize(
    "changes",
    [
        {"book": "draftkings"},
        {"side": "under"},
        {"quote_time": KICK - timedelta(hours=5)},
        {"opposite": None},
    ],
)
def test_republish_cannot_supply_a_noncomparable_board_close(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    opened, closed = KICK - timedelta(hours=6), KICK - timedelta(minutes=25)
    publish_board_to_ledger(_board(51.5, -110, quote_time=opened), tmp_path, now_utc=opened)
    args = {"quote_time": closed, **changes}
    publish_board_to_ledger(_board(52, -106, **args), tmp_path, now_utc=closed)
    row = BetRecordStore(tmp_path).all()[0]
    assert row.clv_method != CLV_METHOD
    assert row.clv_points is None and row.clv_probability is None


@pytest.mark.parametrize(
    "changes",
    [
        {"selection_side": "under"},
        {"bookmaker": "draftkings"},
        {"line": 55.5},
        {"american_price": -150},
    ],
)
def test_dedupe_never_inherits_result_from_a_different_bet_contract(
    changes: dict[str, Any],
) -> None:
    first = replace(_legacy("first", KICK - timedelta(hours=6), None), selection_side="over")
    later = replace(
        first,
        bet_id="later",
        published_at_utc=KICK - timedelta(hours=1),
        result="win",
        won=True,
        roi=100 / 110,
        grading_method=GRADING_METHOD,
        **changes,
    )
    (collapsed,) = dedupe_game_market((later, first))
    assert collapsed.bet_id == "first"
    assert collapsed.result is None and collapsed.roi is None


def test_dedupe_preserves_compatible_validated_result_and_recalculates_entry_clv() -> None:
    first = replace(
        _legacy("first", KICK - timedelta(hours=6), None),
        selection_side="over",
        opening_no_vig_probability=0.5,
    )
    later = replace(
        first,
        bet_id="later",
        published_at_utc=KICK - timedelta(hours=1),
        closing_line=51.5,
        closing_bookmaker="pinnacle",
        closing_timestamp_utc=KICK - timedelta(minutes=15),
        closing_no_vig_probability=0.54,
        closing_source="observations",
        clv_method=CLV_METHOD,
        result="win",
        result_home_score=30,
        result_away_score=24,
        won=True,
        roi=100 / 110,
        grading_method=GRADING_METHOD,
    )
    (collapsed,) = dedupe_game_market((later, first))
    assert collapsed.bet_id == "first" and collapsed.clv_probability == pytest.approx(0.04)
    assert collapsed.result == "win" and collapsed.grading_method == GRADING_METHOD
    assert collapsed.result_home_score == 30 and collapsed.result_away_score == 24


def test_new_one_sided_publish_invalidates_provisional_clv(tmp_path: Path) -> None:
    opened, provisional = KICK - timedelta(hours=6), KICK - timedelta(minutes=30)
    publish_board_to_ledger(_board(51.5, -110, quote_time=opened), tmp_path, now_utc=opened)
    publish_board_to_ledger(_board(52, -110, quote_time=provisional), tmp_path, now_utc=provisional)
    assert BetRecordStore(tmp_path).all()[0].clv_method == CLV_METHOD
    latest = KICK - timedelta(minutes=15)
    publish_board_to_ledger(
        _board(52.5, -115, quote_time=latest, opposite=None), tmp_path, now_utc=latest
    )
    row = BetRecordStore(tmp_path).all()[0]
    assert row.closing_timestamp_utc == latest
    assert row.clv_method is None and row.clv_points is None and row.clv_probability is None
    assert row.to_dict()["clv_unavailable_reason"] == "no validated same-book closing snapshot"


def test_observation_close_replaces_provisional_and_cannot_be_overwritten_by_board(
    tmp_path: Path,
) -> None:
    opened, provisional = KICK - timedelta(hours=6), KICK - timedelta(minutes=30)
    publish_board_to_ledger(_board(51.5, -110, quote_time=opened), tmp_path, now_utc=opened)
    publish_board_to_ledger(_board(52, -110, quote_time=provisional), tmp_path, now_utc=provisional)
    closed = KICK - timedelta(minutes=10)
    decimal = american_to_decimal(-110)
    quotes = [
        OddsObservation(
            observation_id=f"test-only-close:{side}",
            game_id="g1",
            provider="test-only-provider",
            provider_event_id="test-only-event",
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.TOTAL,
            side=side,
            line=52.5,
            american_price=-110,
            decimal_price=decimal,
            implied_probability_raw=1 / decimal,
            provider_timestamp_utc=closed,
            ingested_at_utc=closed,
            is_live=False,
            raw_payload_ref="test-only/raw-close",
        )
        for side in ("Over", "Under")
    ]
    assert (
        attach_closing_lines(
            tmp_path,
            quotes,
            game_id="g1",
            kickoff_utc=KICK,
            home_team_id="SF",
            away_team_id="WAS",
        )
        == 1
    )
    latest = KICK - timedelta(minutes=5)
    publish_board_to_ledger(_board(54.5, -110, quote_time=latest), tmp_path, now_utc=latest)
    row = BetRecordStore(tmp_path).all()[0]
    assert row.closing_source == "observations"
    assert row.closing_line == 52.5 and row.clv_points == 1.0
    assert row.closing_timestamp_utc == closed
