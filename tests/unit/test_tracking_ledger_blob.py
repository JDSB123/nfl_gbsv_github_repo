"""Blob-backed ledger updates: closing/grade writes persist, batch is one round-trip."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from gbsv_nfl.tracking.ledger import BetRecord, BetRecordStore


class _Download:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def readall(self) -> bytes:
        return self.data


class _Blob:
    def __init__(self, store: _Service, name: str) -> None:
        self.store, self.name, self.blob_name = store, name, name

    def download_blob(self) -> _Download:
        self.store.downloads[self.name] = self.store.downloads.get(self.name, 0) + 1
        return _Download(self.store.data[self.name])

    def upload_blob(self, data: bytes, overwrite: bool = False) -> None:
        self.store.uploads[self.name] = self.store.uploads.get(self.name, 0) + 1
        self.store.data[self.name] = data


class _Service:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.downloads: dict[str, int] = {}
        self.uploads: dict[str, int] = {}

    def get_blob_client(self, container: str, name: str) -> _Blob:
        return _Blob(self, name)


class _Lock:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.acquired = 0

    def acquire(self, wait: bool = False, wait_timeout_seconds: int = 10) -> bool:
        return True

    def release(self) -> None:
        return None


def _record(bet_id: str, game_id: str = "g1") -> BetRecord:
    return BetRecord(
        bet_id=bet_id,
        game_id=game_id,
        season=2026,
        week=6,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 10, 12, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        selection_side="home",
        published_at_utc=datetime(2026, 10, 12, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )


@pytest.fixture
def blob_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[BetRecordStore, _Service]:
    # Seed a ledger file and serve it as the blob.
    seed = BetRecordStore(tmp_path / "seed")
    seed.persist((_record("b1"), _record("b2"), _record("b3", "g2")))
    service = _Service()
    service.data[BetRecordStore.LEDGER_BLOB] = seed.local_path.read_bytes()
    service.data[BetRecordStore.LOCK_BLOB] = b""
    store = BetRecordStore(tmp_path / "worker")
    monkeypatch.setattr(store, "_blob_configured", lambda: True)
    monkeypatch.setattr(store, "_get_blob_clients", lambda: (service, "c"))
    return store, service


def _blob_records(service: _Service, tmp_path: Path) -> dict[str, BetRecord]:
    check = BetRecordStore(tmp_path / "check")
    check.local_path.parent.mkdir(parents=True)
    check.local_path.write_bytes(service.data[BetRecordStore.LEDGER_BLOB])
    return {r.bet_id: r for r in check.all()}


CLOSE = dict(
    closing_bookmaker="pinnacle",
    closing_selection_side="home",
    closing_line=-4.5,
    closing_american_price=-105,
    closing_implied_probability=0.512,
    closing_timestamp_utc=datetime(2026, 10, 12, 19, 59, tzinfo=UTC),
)
RESULT = dict(
    result="win",
    result_home_score=27,
    result_away_score=20,
    result_segment_home=27,
    result_segment_away=20,
    won=True,
    graded_at_utc=datetime(2026, 10, 13, 4, 0, tzinfo=UTC),
)


@patch("gbsv_nfl.concurrency.locks.DistributedLock", _Lock)
def test_single_closing_update_persists_to_blob(
    blob_ledger: tuple[BetRecordStore, _Service], tmp_path: Path
) -> None:
    store, service = blob_ledger
    assert store.update_closing("b1", **CLOSE) is True  # type: ignore[arg-type]
    rec = _blob_records(service, tmp_path)["b1"]
    assert rec.closing_line == -4.5
    assert rec.clv_points == pytest.approx(1.0)
    # The worker's local ledger copy is never created or touched.
    assert not store.local_path.exists()


@patch("gbsv_nfl.concurrency.locks.DistributedLock", _Lock)
def test_batch_downloads_once_uploads_once_and_persists_all(
    blob_ledger: tuple[BetRecordStore, _Service], tmp_path: Path
) -> None:
    store, service = blob_ledger
    with store.batch():
        for game in ("g1", "g2"):
            for rec in store.for_game(game):
                assert store.update_closing(rec.bet_id, **CLOSE)  # type: ignore[arg-type]
                assert store.update_result(rec.bet_id, **RESULT)  # type: ignore[arg-type]
    assert service.downloads[BetRecordStore.LEDGER_BLOB] == 1
    assert service.uploads[BetRecordStore.LEDGER_BLOB] == 1
    recs = _blob_records(service, tmp_path)
    assert all(r.closing_line == -4.5 and r.result == "win" for r in recs.values())
    assert not store.local_path.exists()


@patch("gbsv_nfl.concurrency.locks.DistributedLock", _Lock)
def test_batch_without_changes_does_not_upload(
    blob_ledger: tuple[BetRecordStore, _Service],
) -> None:
    store, service = blob_ledger
    with store.batch():
        assert store.update_closing("missing", **CLOSE) is False  # type: ignore[arg-type]
    assert service.downloads[BetRecordStore.LEDGER_BLOB] == 1
    assert BetRecordStore.LEDGER_BLOB not in service.uploads


@patch("gbsv_nfl.concurrency.locks.DistributedLock", _Lock)
def test_batch_error_uploads_nothing(blob_ledger: tuple[BetRecordStore, _Service]) -> None:
    store, service = blob_ledger
    with pytest.raises(RuntimeError), store.batch():
        store.update_result("b1", **RESULT)  # type: ignore[arg-type]
        raise RuntimeError("boom")
    assert BetRecordStore.LEDGER_BLOB not in service.uploads
    assert store._session_path is None


def test_batch_is_noop_without_blob(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_record("b1"),))
    with store.batch():
        assert store.update_result("b1", **RESULT)  # type: ignore[arg-type]
    assert store.all()[0].result == "win"


@patch("gbsv_nfl.concurrency.locks.DistributedLock", _Lock)
def test_duplicate_publishes_refresh_every_comparable_blob_entry(
    blob_ledger: tuple[BetRecordStore, _Service], tmp_path: Path
) -> None:
    store, service = blob_ledger
    latest = tuple(
        replace(
            _record(bet_id, game_id),
            line=-4.5,
            published_at_utc=datetime(2026, 10, 12, 19, 45, tzinfo=UTC),
            quote_timestamp_utc=datetime(2026, 10, 12, 19, 40, tzinfo=UTC),
            opening_no_vig_probability=0.5,
        )
        for bet_id, game_id in (("b1", "g1"), ("b3", "g2"))
    )
    assert store.persist(latest) == (0, 2)
    records = _blob_records(service, tmp_path)
    for bet_id in ("b1", "b3"):
        assert records[bet_id].line == -3.5
        assert records[bet_id].closing_line == -4.5
        assert records[bet_id].clv_points == 1.0
        assert records[bet_id].closing_source == "board_last_publish"
    assert records["b2"].closing_source is None
