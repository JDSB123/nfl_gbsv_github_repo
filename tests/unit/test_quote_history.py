"""Regression tests for board-time quote evidence retention."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.quote_history import board_quote_cutoffs, latest_quote_context
from gbsv_nfl.storage.observation_store import ObservationStoreProtocol

NOW = datetime(2026, 10, 25, 16, tzinfo=UTC)
BUILT = NOW - timedelta(minutes=30)
START = NOW - timedelta(hours=8)


def _obs(
    identity: str, when: datetime, *, live: bool = False, line: float = 3.5, side: str = "BUF"
) -> OddsObservation:
    return OddsObservation(
        observation_id=identity, game_id="g1", provider="the_odds_api", provider_event_id="g1",
        bookmaker="book", segment=Segment.FULL_GAME, market=Market.SPREAD, side=side, line=line,
        american_price=-110, decimal_price=1.91, implied_probability_raw=1 / 1.91,
        provider_timestamp_utc=when, ingested_at_utc=when, is_live=live, raw_payload_ref="raw/test",
    )


def _store(rows: list[OddsObservation]) -> Any:
    store = MagicMock(spec=ObservationStoreProtocol)
    def read(start: datetime, end: datetime, **kwargs: Any) -> list[OddsObservation]:
        del kwargs
        return [r for r in rows if start <= r.provider_timestamp_utc <= end]
    store.iter_between_utc.side_effect = read
    return store


def test_preserves_board_snapshot_after_many_unchanged_captures() -> None:
    rows = [
        _obs("board", BUILT - timedelta(minutes=5)),
        _obs("board-away", BUILT - timedelta(minutes=5), side="NYJ", line=-3.5),
    ]
    for i in range(1, 20):
        rows.extend([
            _obs(f"later-{i}", BUILT + timedelta(minutes=i)),
            _obs(f"later-away-{i}", BUILT + timedelta(minutes=i), side="NYJ", line=-3.5),
        ])
    store = _store(rows)
    retained = latest_quote_context(store, ["g1"], START, NOW, historical_cutoffs=[BUILT])
    assert {r.observation_id for r in retained} == {
        "board", "board-away", "later-19", "later-away-19"
    }
    assert store.iter_between_utc.call_count == 2


def test_default_read_remains_latest_only() -> None:
    store = _store([_obs("old", BUILT), _obs("new", NOW)])
    retained = latest_quote_context(store, ["g1"], START, NOW)
    assert [r.observation_id for r in retained] == ["new"]
    assert store.iter_between_utc.call_count == 1


def test_duplicate_cutoffs_do_not_duplicate_quotes_or_queries() -> None:
    store = _store([_obs("same", BUILT)])
    retained = latest_quote_context(
        store, ["g1"], START, NOW, historical_cutoffs=[BUILT, BUILT, NOW]
    )
    assert [r.observation_id for r in retained] == ["same"]
    assert store.iter_between_utc.call_count == 2


def test_tied_alternate_lines_are_preserved_but_live_quotes_are_not() -> None:
    store = _store([
        _obs("line1", BUILT), _obs("line2", BUILT, line=4.5), _obs("live", NOW, live=True)
    ])
    retained = latest_quote_context(store, ["g1"], START, NOW)
    assert {r.observation_id for r in retained} == {"line1", "line2"}


def test_cutoff_uses_later_of_board_build_and_displayed_quote() -> None:
    def row(quoted: datetime, built: datetime) -> dict[str, Any]:
        return {"board_quote": {
            "quote_asof_utc": quoted.isoformat(), "board_built_utc": built.isoformat()
        }}
    predictions = {"g1": {"a": row(BUILT - timedelta(minutes=5), BUILT),
                          "b": row(BUILT + timedelta(minutes=1), BUILT)}}
    assert board_quote_cutoffs(predictions, START, NOW) == (BUILT, BUILT + timedelta(minutes=1))


def test_unusable_cutoffs_do_not_widen_window() -> None:
    predictions: dict[str, dict[str, dict[str, Any]]] = {"g1": {
        "missing": {}, "bad": {"board_quote": {"quote_asof_utc": "invalid"}},
        "future": {"board_quote": {"quote_asof_utc": (NOW + timedelta(seconds=1)).isoformat()}},
        "old": {"board_quote": {"quote_asof_utc": (START - timedelta(seconds=1)).isoformat()}},
    }}
    assert board_quote_cutoffs(predictions, START, NOW) == ()


def test_naive_cutoff_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        latest_quote_context(
            _store([]), ["g1"], START, NOW, historical_cutoffs=[datetime(2026, 1, 1)]
        )


def test_empty_candidate_list_never_reads_storage() -> None:
    store = _store([])
    assert latest_quote_context(store, [], START, NOW, historical_cutoffs=[BUILT]) == ()
    store.iter_between_utc.assert_not_called()


def test_newer_one_sided_snapshot_cannot_resurrect_old_pair() -> None:
    store = _store([
        _obs("old-home", BUILT),
        _obs("old-away", BUILT, side="NYJ", line=-3.5),
        _obs("new-home", NOW),
    ])
    retained = latest_quote_context(store, ["g1"], START, NOW, historical_cutoffs=[BUILT])
    assert {r.observation_id for r in retained} == {"old-away", "new-home"}
