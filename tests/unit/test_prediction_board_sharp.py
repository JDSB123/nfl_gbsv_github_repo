from datetime import UTC, datetime

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, OddsObservation
from gbsv_nfl.evaluation.predictions import build_prediction_cells
from gbsv_nfl.pipeline.board import public_board_view


def _game() -> CanonicalGame:
    return CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 20, 20, tzinfo=UTC),
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
    )


def _quote(bookmaker: str, line: float, price: int, minute: int) -> OddsObservation:
    stamp = datetime(2026, 8, 30, 15, minute, tzinfo=UTC)
    return OddsObservation(
        observation_id=f"obs-{bookmaker}",
        game_id="game-1",
        provider="test-provider",
        provider_event_id="event-1",
        bookmaker=bookmaker,
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side="Seattle Seahawks",
        line=line,
        american_price=price,
        decimal_price=1.91,
        implied_probability_raw=0.5235602094,
        provider_timestamp_utc=stamp,
        ingested_at_utc=stamp,
        is_live=False,
        raw_payload_ref="raw-1",
    )


def test_prediction_cell_exposes_sharp_vs_square() -> None:
    cells = build_prediction_cells(
        _game(),
        (
            _quote("pinnacle", -3.5, -104, 0),
            _quote("bovada", -3.0, -110, 8),
            _quote("draftkings", -3.0, -108, 7),
        ),
        as_of_utc=datetime(2026, 8, 31, tzinfo=UTC),
    )
    fg_spread = next(
        cell
        for cell in cells
        if cell.segment is Segment.FULL_GAME and cell.market is Market.SPREAD
    )
    assert fg_spread.bookmaker == "pinnacle"
    assert fg_spread.book_class == "sharp"
    assert fg_spread.sharp_bookmaker == "pinnacle"
    assert fg_spread.square_bookmaker == "draftkings"
    assert fg_spread.sharp_square_status == "sharp_vs_square"
    assert fg_spread.sharp_square_line_delta == -0.5
    assert fg_spread.decision.value == "PASS"


def test_public_board_view_includes_sharp_square_keys() -> None:
    payload = {
        "staking_policy": "PASS",
        "model_version": "pred-v1.0.0",
        "run_id": "run",
        "season": 2026,
        "game_count": 1,
        "board_sha256": "abc",
        "capture": {"game_id": "game-1"},
        "games": [
            {
                "game": {
                    "game_id": "game-1",
                    "week": 1,
                    "home_team_id": "SEA",
                    "away_team_id": "NE",
                },
                "quoted_cell_count": 1,
                "cells": [
                    {
                        "segment": "FG",
                        "market": "spread",
                        "availability": "AVAILABLE",
                        "decision": "PASS",
                        "bookmaker": "pinnacle",
                        "book_class": "sharp",
                        "line": -3.5,
                        "american_price": -104,
                        "sharp_bookmaker": "pinnacle",
                        "sharp_line": -3.5,
                        "sharp_american_price": -104,
                        "square_bookmaker": "draftkings",
                        "square_line": -3.0,
                        "square_american_price": -108,
                        "sharp_square_status": "sharp_vs_square",
                        "sharp_square_line_delta": -0.5,
                        "sharp_square_price_delta": 4,
                        "sharp_book_count": 1,
                        "square_book_count": 1,
                        "clv": None,
                    }
                ],
            }
        ],
    }
    view = public_board_view(payload)
    cell = view["quoted_games"][0]["cells"][0]
    assert cell["bookmaker"] == "pinnacle"
    assert cell["square_bookmaker"] == "draftkings"
    assert view["sharp_square"]["cells_compared"] == 1
    assert view["sharp_square"]["cells_line_disagree"] == 1
    assert view["staking_policy"] == "PASS"
