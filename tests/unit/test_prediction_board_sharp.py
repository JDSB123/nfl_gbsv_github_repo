from datetime import UTC, datetime
from typing import Any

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
        # Within the 8 h quote-freshness limit of the 15:00-15:08 quotes.
        as_of_utc=datetime(2026, 8, 30, 20, tzinfo=UTC),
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
    # Legacy single-game capture shape from older persisted boards still resolves.
    assert view["quoted_games"][0]["captured_this_run"] is True
    assert view["freshness"] == "UNKNOWN"
    assert view["generated_at_utc"] is None


def _game_entry(game_id: str, quoted: int, *, status: str = "sharp_only") -> dict[str, Any]:
    return {
        "game": {"game_id": game_id, "week": 1, "home_team_id": "SEA", "away_team_id": "NE"},
        "quoted_cell_count": quoted,
        "cells": [
            {
                "segment": "FG",
                "market": "spread",
                "availability": "AVAILABLE" if quoted else "UNAVAILABLE",
                "decision": "PASS" if quoted else "UNAVAILABLE",
                "sharp_square_status": status,
            }
        ],
    }


def test_public_board_view_exposes_cells_for_quoted_and_captured_games() -> None:
    payload = {
        "generated_at_utc": "2026-10-03T12:00:00+00:00",
        "capture": {"game_ids": ["game-1", "game-2"], "captured_event_count": 2},
        "games": [
            _game_entry("game-1", 1),
            _game_entry("game-2", 0, status="unavailable"),
            _game_entry("game-3", 1),
            _game_entry("game-4", 0, status="unavailable"),
        ],
    }
    view = public_board_view(
        payload,
        now_utc=datetime(2026, 10, 3, 14, 0, tzinfo=UTC),
        max_board_age_hours=8,
    )
    by_id = {entry["game_id"]: entry for entry in view["quoted_games"]}
    # Quoted games expose existing cells even without a paid capture in this run;
    # captured_this_run still distinguishes captures. Unquoted uncaptured rows are omitted.
    assert set(by_id) == {"game-1", "game-2", "game-3"}
    assert by_id["game-1"]["captured_this_run"] is True and "cells" in by_id["game-1"]
    assert by_id["game-2"]["captured_this_run"] is True and "cells" in by_id["game-2"]
    assert by_id["game-3"]["captured_this_run"] is False and "cells" in by_id["game-3"]
    # Sharp/square summary aggregates across every game whose cells are visible.
    assert view["sharp_square"]["cells_sharp_only"] == 2
    assert view["freshness"] == "FRESH"
    assert view["board_age_seconds"] == 2 * 3600
    assert view["max_board_age_hours"] == 8


def test_public_board_view_flags_stale_board() -> None:
    payload: dict[str, Any] = {
        "generated_at_utc": "2026-10-01T12:00:00+00:00",
        "games": [],
        "capture": None,
    }
    view = public_board_view(
        payload,
        now_utc=datetime(2026, 10, 3, 14, 0, tzinfo=UTC),
        max_board_age_hours=8,
    )
    assert view["status"] == "AVAILABLE"
    assert view["freshness"] == "STALE"
    assert view["board_age_seconds"] == 50 * 3600


def test_public_board_view_freshness_unknown_without_threshold_or_naive_timestamp() -> None:
    no_threshold = public_board_view(
        {"generated_at_utc": "2026-10-03T12:00:00+00:00", "games": []},
        now_utc=datetime(2026, 10, 3, 14, 0, tzinfo=UTC),
    )
    assert no_threshold["freshness"] == "UNKNOWN"
    assert no_threshold["board_age_seconds"] == 2 * 3600
    naive = public_board_view(
        {"generated_at_utc": "2026-10-03T12:00:00", "games": []},
        now_utc=datetime(2026, 10, 3, 14, 0, tzinfo=UTC),
        max_board_age_hours=8,
    )
    assert naive["freshness"] == "UNKNOWN"
    assert naive["board_age_seconds"] is None
