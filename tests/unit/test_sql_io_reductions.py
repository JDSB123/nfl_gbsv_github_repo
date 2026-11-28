"""SQL/blob I/O reductions (2026-11-25): same results, far fewer reads.

Measured before: readiness 100-360 s per picks snapshot (random clustered lookups),
picks hydrate listing all ~84k blobs twice per snapshot, nightly post-game reading
~3-5 min of quotes per game for records that cannot be closed, and the model
pipeline materialising 4 h of quotes only to test for freshness.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from gbsv_nfl.domain.markets import EXPECTED_CELLS
from gbsv_nfl.domain.models import GameStatus, OddsObservation
from gbsv_nfl.evaluation import readiness_observations as ro
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date, generate_freshness_report
from gbsv_nfl.evaluation.readiness_observations import collect_readiness_observations
from gbsv_nfl.pipeline.model_pipeline import check_odds_freshness
from gbsv_nfl.storage.blob_sync import PICKS_LIST_PREFIXES, hydrate_data_dir
from gbsv_nfl.storage.sql_observations import SqlObservationStore
from gbsv_nfl.tracking.closing import closing_quotes_needed
from gbsv_nfl.tracking.ledger import CLV_METHOD, BetRecord

NOW = datetime(2026, 11, 25, 22, tzinfo=UTC)
START = NOW - timedelta(hours=24)


# --- picks hydrate: server-side prefix listing ---------------------------------------


class _Blob:
    def __init__(self, name: str) -> None:
        self.name, self.etag, self.size = name, "e-" + name, 1


class _ListingContainer:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.calls: list[str | None] = []
        self.downloads: list[str] = []

    @property
    def container_client(self) -> _ListingContainer:
        return self

    def list_blobs(self, name_starts_with: str | None = None) -> Iterator[_Blob]:
        self.calls.append(name_starts_with)
        prefix = name_starts_with or ""
        return iter(_Blob(n) for n in self.names if n.startswith(prefix))

    def download_blob(self, name: str) -> bytes:
        self.downloads.append(name)
        return b"x"

    def download_blob_with_etag_streaming(self, name: str, path: Path) -> tuple[str, int]:
        self.downloads.append(name)
        path.write_bytes(b"x")
        return ("e-" + name, 1)


def test_picks_hydrate_lists_only_needed_prefixes(tmp_path: Path) -> None:
    names = [
        "pipeline/2026-11-24/predictions.json",
        "pipeline/2026-11-25/predictions.json",
        "pipeline/2026-11-25/features.json",
        "cache/nflverse_latest_commit.json",
        "tracking/bet_ledger.sqlite3",
        "predictions/latest.json",
        *(f"raw/provider=the_odds_api/date=2026-11-25/sha256={i}.json.gz" for i in range(50)),
    ]
    fake = _ListingContainer(names)
    hydrate_data_dir(tmp_path, fake, profile="picks")  # type: ignore[arg-type]
    assert None not in fake.calls  # never the whole container
    assert set(fake.calls) == set(PICKS_LIST_PREFIXES)
    assert sorted(fake.downloads) == sorted(
        [
            "pipeline/2026-11-25/predictions.json",
            "pipeline/2026-11-25/features.json",
            "cache/nflverse_latest_commit.json",
            "tracking/bet_ledger.sqlite3",
            "predictions/latest.json",
        ]
    )


def test_full_hydrate_still_lists_everything(tmp_path: Path) -> None:
    fake = _ListingContainer(["a.json", "raw/x.json"])
    hydrate_data_dir(tmp_path / "full", fake)  # type: ignore[arg-type]
    assert fake.calls == [None]


# --- readiness: covered window read + immutable id cache -----------------------------


class _Cursor:
    """Routes each statement to canned rows; records what ran."""

    def __init__(self, db: dict[str, tuple[str, str, str, str, str, str]]) -> None:
        # db: observation_id -> (game, provider, book, segment, market, ts_str)
        self.db = db
        self.statements: list[str] = []
        self._rows: list[tuple[Any, ...]] = []
        self.closed = False

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _Cursor:
        self.statements.append(sql)
        if "FROM OPENJSON" in sql:
            ids = json.loads(params[0])
            self._rows = [(i, self.db[i][0], self.db[i][1]) for i in ids if i in self.db]
        elif "WITH (INDEX(" in sql and "WITH typed AS" not in sql:
            self._rows = [(i, v[2], v[3], v[4], v[5]) for i, v in self.db.items()]
        elif "quote_ts IS NULL" in sql:
            self._rows = []
        else:  # canonical typed join (fallback)
            self._rows = []
        return self

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self._rows)

    def close(self) -> None:
        self.closed = True


def _store(cursor: _Cursor) -> MagicMock:
    store = MagicMock(spec=SqlObservationStore)
    store.READINESS_INDEX = SqlObservationStore.READINESS_INDEX
    store.readiness_index_ready.return_value = True
    store._game_id_column_exists.return_value = True
    store._get_connection.return_value.cursor.return_value = cursor
    return store


def _obs(i: int, cell_index: int, when: datetime, game: str = "g1") -> OddsObservation:
    cell = EXPECTED_CELLS[cell_index % len(EXPECTED_CELLS)]
    return OddsObservation(
        observation_id=f"id{i}", game_id=game, provider="the_odds_api", provider_event_id=game,
        bookmaker="book", segment=cell.segment, market=cell.market, side="over", line=20.5,
        american_price=-110, decimal_price=1.91, implied_probability_raw=1 / 1.91,
        provider_timestamp_utc=when, ingested_at_utc=when, is_live=False, raw_payload_ref="r",
    )


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, bytes]]:
    blobs: dict[str, bytes] = {}

    class _C:
        def download_blob(self, name: str) -> bytes | None:
            return blobs.get(name)

        def upload_blob(self, name: str, data: bytes) -> None:
            blobs[name] = data

    ro._id_cache.clear()
    ro._id_cache_state["loaded"] = False
    monkeypatch.setattr(ro, "_id_cache_container", lambda: _C())
    yield blobs
    ro._id_cache.clear()
    ro._id_cache_state["loaded"] = False


def _db(observations: list[OddsObservation]) -> dict[str, tuple[str, str, str, str, str, str]]:
    return {
        o.observation_id: (
            o.game_id, o.provider, o.bookmaker, str(o.segment), str(o.market),
            o.provider_timestamp_utc.strftime("%Y-%m-%dT%H:%M:%S.%f0Z"),
        )
        for o in observations
    }


def test_cached_readiness_matches_reference_and_looks_up_only_new_ids(
    _fresh_cache: dict[str, bytes],
) -> None:
    observations = [
        _obs(i, i, NOW - timedelta(hours=i % 30 * 0.7), game=f"g{i % 3}") for i in range(60)
    ]
    observations = [o for o in observations if START <= o.provider_timestamp_utc <= NOW]
    cursor = _Cursor(_db(observations))
    report, coverage = collect_readiness_observations(
        _store(cursor), START, NOW, provider="the_odds_api", date_str=NOW.date().isoformat()
    )
    assert report == generate_freshness_report(
        tuple(observations), "the_odds_api", NOW.date().isoformat()
    )
    assert coverage == coverage_by_event_book_date(tuple(observations))
    # No per-row join of the window back to the table, and ids were looked up once.
    assert not any("JOIN odds_observations o ON o.observation_id = t.observation_id" in s
                   for s in cursor.statements)
    assert sum("FROM OPENJSON" in s for s in cursor.statements) == 1
    assert ro.ID_CACHE_BLOB in _fresh_cache
    saved = json.loads(gzip.decompress(_fresh_cache[ro.ID_CACHE_BLOB]))
    assert len(saved["rows"]) == len(observations)

    # Next snapshot on a NEW instance: cache comes from the blob; only the new row is looked up.
    ro._id_cache.clear()
    ro._id_cache_state["loaded"] = False
    newer = _obs(999, 3, NOW - timedelta(minutes=5), game="g9")
    cursor2 = _Cursor(_db([*observations, newer]))
    report2, _ = collect_readiness_observations(
        _store(cursor2), START, NOW, provider="the_odds_api", date_str=NOW.date().isoformat()
    )
    assert report2.observation_count == len(observations) + 1
    lookups = [s for s in cursor2.statements if "FROM OPENJSON" in s]
    assert len(lookups) == 1


def test_cached_readiness_falls_back_to_canonical_join_on_missing_identity() -> None:
    observations = [_obs(1, 1, NOW - timedelta(hours=1))]
    cursor = _Cursor(_db(observations))
    original = cursor.execute

    def _no_lookup(sql: str, params: tuple[Any, ...] = ()) -> _Cursor:
        if "FROM OPENJSON" in sql:
            cursor.statements.append(sql)
            cursor._rows = []  # identity vanished -> must not guess
            return cursor
        return original(sql, params)

    cursor.execute = _no_lookup  # type: ignore[method-assign]
    collect_readiness_observations(_store(cursor), START, NOW, provider="p", date_str="d")
    assert any("JOIN odds_observations o ON o.observation_id = t.observation_id" in s
               for s in cursor.statements)


def test_mock_stores_keep_the_canonical_paths() -> None:
    """A store whose capability probes are not real bools never takes the cached path."""
    store = MagicMock(spec=SqlObservationStore)
    cursor = store._get_connection.return_value.cursor.return_value
    cursor.__iter__.return_value = iter([])
    collect_readiness_observations(store, START, NOW, provider="p", date_str="d")
    query = cursor.execute.call_args.args[0]
    assert "OPENJSON" not in query


# --- freshness check: count, never materialise -----------------------------------------


def test_freshness_check_counts_without_materialising() -> None:
    store = MagicMock()
    store.count_between_utc.return_value = 3
    assert check_odds_freshness(store, NOW, freshness_hours=4) is True
    store.count_between_utc.assert_called_once_with(NOW - timedelta(hours=4), NOW)
    store.between_utc.assert_not_called()
    store.count_between_utc.return_value = 0
    assert check_odds_freshness(store, NOW, freshness_hours=4) is False


def test_sql_count_between_uses_index_range_count() -> None:
    store = SqlObservationStore.__new__(SqlObservationStore)
    cursor = MagicMock()
    cursor.execute.return_value.fetchone.side_effect = [(41,), (1,)]
    store._get_connection = MagicMock(return_value=MagicMock(cursor=MagicMock(return_value=cursor)))  # type: ignore[method-assign]
    store._typed_columns_exist = MagicMock(return_value=True)  # type: ignore[method-assign]
    store.readiness_index_ready = MagicMock(return_value=True)  # type: ignore[method-assign]
    assert store.count_between_utc(NOW - timedelta(hours=4), NOW) == 42
    sqls = [c.args[0] for c in cursor.execute.call_args_list]
    assert "COUNT_BIG(*)" in sqls[0] and SqlObservationStore.READINESS_INDEX in sqls[0]
    assert "observation_json" not in sqls[0]
    assert all("SELECT observation_json" not in s for s in sqls)


# --- post-game: read quotes only when a record can be closed ---------------------------


def _record(**kw: Any) -> BetRecord:
    base = BetRecord(
        bet_id="b", game_id="g", season=2026, week=12, home_team_id="SF", away_team_id="MIN",
        kickoff_utc=NOW, segment="FG", market="spread", published_at_utc=NOW - timedelta(hours=5),
        model_probability=0.5, model_family="m", bookmaker="pinnacle", line=-3.5,
        american_price=-110, implied_probability_book=0.52, edge=0.01, stake_policy="PASS",
        stake_amount=None, stake_type="paper", block_reason=None, selection_side="home",
    )
    return replace(base, **kw)


def test_closing_quotes_needed() -> None:
    blocked = _record(bookmaker="N/A", line=None, american_price=None, selection_side=None,
                      block_reason="no primary-side quote at as-of")
    assert closing_quotes_needed([blocked]) is False  # Nov 2026 ledger: every record
    assert closing_quotes_needed([]) is False
    assert closing_quotes_needed([_record()]) is True
    assert closing_quotes_needed([_record(selection_side=None)]) is True  # legacy, priced
    assert closing_quotes_needed([_record(selection_side=None, line=None)]) is False
    assert closing_quotes_needed(
        [_record(selection_side=None, line=None, market="moneyline")]
    ) is True
    done = _record(clv_method=CLV_METHOD, closing_source="same_book")
    assert closing_quotes_needed([done]) is False
    assert closing_quotes_needed([_record(clv_method=CLV_METHOD,
                                          closing_source="board_last_publish")]) is True
    assert closing_quotes_needed([blocked, _record()]) is True


def test_post_game_skips_quote_reads_for_unclosable_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gbsv_nfl.pipeline import post_game

    game = MagicMock()
    game.game.status = GameStatus.FINAL
    game.game.scheduled_start_utc = datetime.now(UTC) - timedelta(days=1)
    game.game.game_id = "g"
    game.home_score, game.away_score = 20, 17
    schedule = MagicMock(records=[game])
    monkeypatch.setattr(post_game, "NflverseSchedules",
                        lambda _raw: MagicMock(fetch=lambda _s: schedule))
    obs_store = MagicMock()
    monkeypatch.setattr(post_game, "create_observation_store", lambda _d: obs_store)
    ledger = MagicMock()
    ledger.batch.return_value.__enter__.return_value = ledger
    ledger.for_game.return_value = (
        _record(bookmaker="N/A", line=None, american_price=None, selection_side=None),
    )
    monkeypatch.setattr(post_game, "BetRecordStore", lambda _d: ledger)
    monkeypatch.setattr(post_game, "grade_game_bets", lambda *a, **k: 0)
    result = post_game.enrich_completed_games(tmp_path, season=2026, lookback_days=10)
    obs_store.iter_between_utc.assert_not_called()
    assert result["games_quotes_skipped"] == 1 and result["games_processed"] == 1
