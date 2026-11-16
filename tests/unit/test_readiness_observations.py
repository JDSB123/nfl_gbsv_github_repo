"""Exact summary parity, window boundaries, and malformed SQL result coverage."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date, generate_freshness_report
from gbsv_nfl.evaluation.readiness_observations import collect_readiness_observations
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.sql_observations import SqlObservationStore

NOW = datetime(2026, 10, 25, 2, tzinfo=UTC)
START = NOW - timedelta(hours=8)


def _observation(
    identity: str, when: datetime, segment: Segment, market: Market, *, game: str = "g1",
    book: str = "book", live: bool = False,
) -> OddsObservation:
    return OddsObservation(
        observation_id=identity, game_id=game, provider="the_odds_api", provider_event_id=game,
        bookmaker=book, segment=segment, market=market,
        side="BUF" if market in {Market.SPREAD, Market.MONEYLINE} else "over",
        line=None if market == Market.MONEYLINE else 20.5,
        american_price=-110, decimal_price=1.91, implied_probability_raw=1 / 1.91,
        provider_timestamp_utc=when, ingested_at_utc=when, is_live=live, raw_payload_ref="raw/test",
    )


def test_portable_summary_matches_reference_across_dates_and_all_cells(tmp_path: Path) -> None:
    observations = (
        *(
            _observation(str(i), NOW - timedelta(hours=i % 7), cell.segment, cell.market)
            for i, cell in enumerate(EXPECTED_CELLS)
        ),
        _observation("live", START, Segment.FULL_GAME, Market.MONEYLINE, live=True),
        _observation("other", NOW, Segment.FULL_GAME, Market.TOTAL, game="g2", book="other"),
    )
    store = ObservationStore(tmp_path)
    store.persist(observations)
    report, coverage = collect_readiness_observations(
        store, START, NOW, provider="the_odds_api", date_str=NOW.date().isoformat()
    )
    assert report == generate_freshness_report(observations, "the_odds_api", NOW.date().isoformat())
    assert coverage == coverage_by_event_book_date(observations)
    assert report.observation_count == 17


def test_sql_summary_matches_reference_and_uses_no_rank_reduction() -> None:
    observations = tuple(
        _observation(str(i), NOW, cell.segment, cell.market)
        for i, cell in enumerate(EXPECTED_CELLS)
    )
    store = MagicMock(spec=SqlObservationStore)
    store.readiness_index_ready.return_value = False  # pre-migration JSON read
    cursor = store._get_connection.return_value.cursor.return_value
    cursor.__iter__.return_value = iter([
        ("g1", "the_odds_api", "book", NOW.date().isoformat(), str(cell.segment),
         str(cell.market), 1, NOW.isoformat()) for cell in EXPECTED_CELLS
    ])
    report, coverage = collect_readiness_observations(
        store, START, NOW, provider="the_odds_api", date_str=NOW.date().isoformat()
    )
    assert report == generate_freshness_report(observations, "the_odds_api", NOW.date().isoformat())
    assert coverage == coverage_by_event_book_date(observations)
    query, params = cursor.execute.call_args.args
    assert "COUNT_BIG(*)" in query
    assert "JSON_VALUE(observation_json, '$.provider_timestamp_utc')" in query
    assert "GROUP BY" in query
    assert all(term not in query.upper() for term in ("TOP ", "DENSE_RANK", "UPDATE ", "DELETE "))
    assert params == (
        START.date().isoformat(), NOW.date().isoformat(), START.isoformat(), NOW.isoformat()
    )
    store.between_utc.assert_not_called()
    store.iter_between_utc.assert_not_called()
    cursor.close.assert_called_once()


def test_sql_aggregate_keeps_exact_multiplicity() -> None:
    store = MagicMock(spec=SqlObservationStore)
    cursor = store._get_connection.return_value.cursor.return_value
    cursor.__iter__.return_value = iter([
        ("g1", "the_odds_api", "book", "2026-10-25", "FG", "total", 1000000, NOW.isoformat())
    ])
    report, coverage = collect_readiness_observations(store, START, NOW, provider="p", date_str="d")
    assert report.observation_count == 1000000
    assert report.games_covered == 1
    assert report.quoted_cell_count_distribution == {1: 1}
    assert next(
        r.quote_count for r in coverage[0].rows
        if r.market == Market.TOTAL and r.segment == Segment.FULL_GAME
    ) == 1000000


@pytest.mark.parametrize("row", [
    ("g1", "p", "b", None, "FG", "total", 1, None),
    ("", "p", "b", "2026-10-25", "FG", "total", 1, NOW.isoformat()),
    ("g1", "p", "b", "2026-10-25", "FG", "invalid", 1, NOW.isoformat()),
    ("g1", "p", "b", "2026-10-25", "FG", "total", 0, NOW.isoformat()),
    ("g1", "p", "b", "2026-10-24", "FG", "total", 1, NOW.isoformat()),
    ("g1", "p", "b", "2026-10-25", "FG", "total", 1, (NOW + timedelta(seconds=1)).isoformat()),
    ("g1", "p", "b", "2026-10-25", "FG", "total", 1, "2026-10-25T02:00:00"),
])
def test_invalid_sql_summary_is_not_silently_accepted(row: tuple[object, ...]) -> None:
    store = MagicMock(spec=SqlObservationStore)
    cursor = store._get_connection.return_value.cursor.return_value
    cursor.__iter__.return_value = iter([row])
    with pytest.raises(ValueError):
        collect_readiness_observations(store, START, NOW, provider="p", date_str="d")
    cursor.close.assert_called_once()


def test_sql_failure_propagates_and_closes_cursor() -> None:
    store = MagicMock(spec=SqlObservationStore)
    cursor = store._get_connection.return_value.cursor.return_value
    cursor.execute.side_effect = RuntimeError("read failed")
    with pytest.raises(RuntimeError, match="read failed"):
        collect_readiness_observations(store, START, NOW, provider="p", date_str="d")
    cursor.close.assert_called_once()


def test_empty_sql_summary_matches_empty_reference() -> None:
    store = MagicMock(spec=SqlObservationStore)
    cursor = store._get_connection.return_value.cursor.return_value
    cursor.__iter__.return_value = iter([])
    report, coverage = collect_readiness_observations(store, START, NOW, provider="p", date_str="d")
    assert report == generate_freshness_report((), "p", "d")
    assert coverage == ()
