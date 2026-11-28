import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.evaluation.coverage import coverage_by_cell, coverage_by_event_book_date
from gbsv_nfl.providers.normalization import (
    DROP_REASON_UNRESOLVED_TEAM_TOTAL,
    normalize_event_odds,
)
from gbsv_nfl.storage.observations import ObservationStore


def test_sanitized_direct_quotes_replay_without_derived_team_totals() -> None:
    payload = {
        "id": "sanitized-event",
        "home_team": "Philadelphia Eagles",
        "away_team": "Dallas Cowboys",
        "bookmakers": [
            {
                "key": "sanitized-book",
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": "2026-08-14T20:00:00Z",
                        "outcomes": [
                            {"name": "Dallas Cowboys", "price": 2.2},
                            {"name": "Philadelphia Eagles", "price": 1.75},
                        ],
                    },
                    {
                        "key": "team_totals_q1",
                        "last_update": "2026-08-14T20:00:00Z",
                        "outcomes": [
                            {
                                "name": "Over",
                                "description": "Dallas Cowboys",
                                "price": 1.9,
                                "point": 3.5,
                            },
                            {
                                "name": "Under",
                                "description": "Dallas Cowboys",
                                "price": 1.9,
                                "point": 3.5,
                            },
                            {
                                "name": "Over",
                                "description": "Philadelphia Eagles",
                                "price": 1.8,
                                "point": 6.5,
                            },
                            {
                                "name": "Under",
                                "description": "Philadelphia Eagles",
                                "price": 2.0,
                                "point": 6.5,
                            },
                        ],
                    },
                ],
            }
        ],
    }
    observations = normalize_event_odds(
        payload,
        game_id="game-1",
        raw_payload_ref="raw/test.json.gz#sha256=test-only",
        ingested_at_utc=datetime(2026, 8, 14, 20, 1, tzinfo=UTC),
    ).observations
    cells = {(observation.segment, observation.market) for observation in observations}
    assert cells == {
        (Segment.FULL_GAME, Market.MONEYLINE),
        (Segment.FIRST_QUARTER, Market.AWAY_TEAM_TOTAL),
        (Segment.FIRST_QUARTER, Market.HOME_TEAM_TOTAL),
    }
    assert all(
        observation.source_quality_flags == ("UNKNOWN_BOOKMAKER",) for observation in observations
    )
    coverage = coverage_by_cell(observations)
    assert len(coverage) == 15
    assert sum(row.games_with_quote > 0 for row in coverage) == 3
    by_book = coverage_by_event_book_date(observations)
    assert len(by_book) == 1
    assert by_book[0].quoted_cell_count == 3
    assert len(by_book[0].rows) == 15
    assert (
        next(
            row
            for row in by_book[0].rows
            if (row.segment, row.market) == (Segment.FIRST_HALF, Market.SPREAD)
        ).quote_count
        == 0
    )


def test_one_sided_market_is_detected() -> None:
    payload = {
        "id": "sanitized-event",
        "home_team": "Philadelphia Eagles",
        "away_team": "Dallas Cowboys",
        "bookmakers": [
            {
                "key": "sanitized-book",
                "markets": [
                    {
                        "key": "totals_h1",
                        "last_update": "2026-08-14T20:00:00Z",
                        "outcomes": [{"name": "Over", "price": 1.9, "point": 23.5}],
                    }
                ],
            }
        ],
    }
    observations = normalize_event_odds(
        payload,
        game_id="game-1",
        raw_payload_ref="test-only",
        ingested_at_utc=datetime(2026, 8, 14, 20, 1, tzinfo=UTC),
    ).observations
    assert observations[0].source_quality_flags == (
        "MALFORMED_ONE_SIDED_MARKET",
        "UNKNOWN_BOOKMAKER",
    )


def test_team_totals_split_uses_canonical_team_identity() -> None:
    payload = {
        "id": "event-1",
        "home_team": "Philadelphia Eagles",
        "away_team": "Dallas Cowboys",
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "team_totals",
                        "last_update": "2026-08-14T20:00:00Z",
                        "outcomes": [
                            {
                                "name": "Over",
                                "description": "DAL",
                                "price": 1.9,
                                "point": 21.5,
                            },
                            {
                                "name": "Under",
                                "description": "DAL",
                                "price": 1.91,
                                "point": 21.5,
                            },
                            {
                                "name": "Over",
                                "description": "PHI",
                                "price": 1.87,
                                "point": 24.5,
                            },
                            {
                                "name": "Under",
                                "description": "PHI",
                                "price": 1.95,
                                "point": 24.5,
                            },
                        ],
                    }
                ],
            }
        ],
    }
    normalized = normalize_event_odds(
        payload,
        game_id="game-1",
        raw_payload_ref="raw/test.json.gz#sha256=test-only",
        ingested_at_utc=datetime(2026, 8, 14, 20, 1, tzinfo=UTC),
    )
    observations = normalized.observations
    assert normalized.dropped == ()
    cells = {(observation.segment, observation.market) for observation in observations}
    assert cells == {
        (Segment.FULL_GAME, Market.AWAY_TEAM_TOTAL),
        (Segment.FULL_GAME, Market.HOME_TEAM_TOTAL),
    }
    assert all(not observation.source_quality_flags for observation in observations)
    assert all(observation.bookmaker == "pinnacle" for observation in observations)


def test_unresolved_team_total_description_is_dropped_with_audit_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    payload = {
        "id": "event-1",
        "home_team": "Philadelphia Eagles",
        "away_team": "Dallas Cowboys",
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "team_totals",
                        "last_update": "2026-08-14T20:00:00Z",
                        "outcomes": [
                            {
                                "name": "Over",
                                "description": "Pinnacle Home Team Scoring",
                                "price": 1.9,
                                "point": 21.5,
                            },
                            {
                                "name": "Under",
                                "description": "Pinnacle Home Team Scoring",
                                "price": 1.91,
                                "point": 21.5,
                            },
                        ],
                    }
                ],
            }
        ],
    }
    with caplog.at_level(logging.WARNING, logger="gbsv_nfl.providers.normalization"):
        normalized = normalize_event_odds(
            payload,
            game_id="game-1",
            raw_payload_ref="raw/test.json.gz#sha256=test-only",
            ingested_at_utc=datetime(2026, 8, 14, 20, 1, tzinfo=UTC),
        )
    assert normalized.observations == ()
    assert len(normalized.dropped) == 2
    dropped = normalized.dropped[0]
    assert dropped.reason == DROP_REASON_UNRESOLVED_TEAM_TOTAL
    assert dropped.bookmaker == "pinnacle"
    assert dropped.provider_market_key == "team_totals"
    assert dropped.description == "Pinnacle Home Team Scoring"
    assert dropped.game_id == "game-1"
    assert dropped.raw_payload_ref == "raw/test.json.gz#sha256=test-only"
    assert {item.outcome_name for item in normalized.dropped} == {"Over", "Under"}
    assert len({item.dropped_quote_id for item in normalized.dropped}) == 2
    messages = [record.getMessage() for record in caplog.records]
    assert any("dropped unresolved team-total quote" in message for message in messages)
    assert any("Pinnacle Home Team Scoring" in message for message in messages)


def test_dropped_quotes_persist_idempotently_in_silver_store(tmp_path: Path) -> None:
    payload = {
        "id": "event-1",
        "home_team": "Philadelphia Eagles",
        "away_team": "Dallas Cowboys",
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "team_totals",
                        "last_update": "2026-08-14T20:00:00Z",
                        "outcomes": [
                            {"name": "Over", "description": "Nope", "price": 1.9, "point": 21.5},
                            {"name": "Under", "description": "DAL", "price": 1.91, "point": 21.5},
                        ],
                    }
                ],
            }
        ],
    }
    normalized = normalize_event_odds(
        payload,
        game_id="game-1",
        raw_payload_ref="raw/test.json.gz#sha256=test-only",
        ingested_at_utc=datetime(2026, 8, 14, 20, 1, tzinfo=UTC),
    )
    assert len(normalized.observations) == 1
    assert len(normalized.dropped) == 1
    store = ObservationStore(tmp_path)
    first = store.persist_normalized(normalized.observations, normalized.dropped)
    assert first.observations.inserted_count == 1
    assert first.dropped_inserted_count == 1
    assert first.dropped_duplicate_count == 0
    second = store.persist_normalized(normalized.observations, normalized.dropped)
    assert second.observations.inserted_count == 0
    assert second.dropped_inserted_count == 0
    assert second.dropped_duplicate_count == 1
    stored = store.dropped_quotes(game_id="game-1")
    assert stored == normalized.dropped
    assert store.dropped_quotes(game_id="other") == ()
    assert len(store.all()) == 1

