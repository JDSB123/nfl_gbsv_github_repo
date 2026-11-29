"""Live CLV report over the bet ledger.

Every ledger record below is a synthetic TEST FIXTURE (ids prefixed ``test-``). None of
it is production data.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.evaluation.live_clv import (
    KIND_BET,
    KIND_LEAN,
    KIND_QUOTED_PASS,
    KIND_UNQUOTED,
    REASON_CLOSE_ONE_SIDED,
    REASON_ENTRY_ONE_SIDED,
    REASON_LEGACY_CLOSE,
    REASON_LINE_MOVED,
    REASON_NAIVE_KICKOFF,
    REASON_NO_CLOSE,
    REASON_NO_ENTRY_QUOTE,
    REASON_NO_SIDE,
    REASON_PENDING,
    STATUS_COMPARABLE,
    STATUS_MISSING,
    STATUS_PENDING,
    STATUS_POINTS_ONLY,
    build_live_clv_report,
    clv_status,
    describe,
    ledger_clv_summary,
    read_ledger_records,
    record_kind,
    render_markdown,
)
from gbsv_nfl.tracking.ledger import CLV_METHOD, BetRecord, BetRecordStore
from gbsv_nfl.tracking.publisher import LEAN_BLOCK_REASON

KICKOFF = datetime(2026, 10, 4, 17, 0, tzinfo=UTC)
AS_OF = datetime(2026, 10, 20, tzinfo=UTC)


def _record(
    game: str = "test-game-1",
    *,
    segment: str = "FG",
    market: str = "spread",
    week: int | None = 5,
    kind: str = KIND_LEAN,
    side: str | None = "home",
    line: float | None = -3.0,
    kickoff: datetime = KICKOFF,
    clv_probability: float | None = 0.02,
    clv_points: float | None = 0.5,
    closed: bool = True,
    **overrides: Any,
) -> BetRecord:
    """TEST FIXTURE ledger record with a validated same-book close by default."""
    stake_policy = {KIND_BET: "BET", KIND_UNQUOTED: "NO_BET"}.get(kind, "PASS")
    block_reason = {KIND_LEAN: LEAN_BLOCK_REASON, KIND_QUOTED_PASS: "decision=PASS"}.get(
        kind, "availability=UNAVAILABLE" if kind == KIND_UNQUOTED else None
    )
    base = BetRecord(
        bet_id=f"test-{game}-{segment}-{market}",
        game_id=game,
        season=2026,
        week=week,
        home_team_id="CHI",
        away_team_id="PHI",
        kickoff_utc=kickoff,
        segment=segment,
        market=market,
        published_at_utc=kickoff - timedelta(hours=20),
        model_probability=0.55,
        model_family="test-family",
        bookmaker="N/A" if kind == KIND_UNQUOTED else "test-book",
        line=line,
        american_price=None if kind == KIND_UNQUOTED else -110,
        implied_probability_book=0.5238,
        edge=0.03,
        stake_policy=stake_policy,
        stake_amount=None,
        stake_type="paper",
        block_reason=block_reason,
        selection_side=side,
        opening_no_vig_probability=0.5,
        closing_no_vig_probability=(0.5 + clv_probability) if clv_probability is not None else None,
        closing_bookmaker="test-book" if closed else None,
        closing_line=line,
        closing_timestamp_utc=kickoff - timedelta(minutes=5) if closed else None,
        clv_method=CLV_METHOD if closed else None,
        clv_probability=clv_probability if closed else None,
        clv_points=clv_points if closed else None,
        closing_source="observations" if closed else None,
    )
    return replace(base, **overrides)


def test_record_kind_follows_published_decision() -> None:
    assert record_kind(_record(kind=KIND_BET)) == KIND_BET
    assert record_kind(_record(kind=KIND_LEAN)) == KIND_LEAN
    assert record_kind(_record(kind=KIND_QUOTED_PASS)) == KIND_QUOTED_PASS
    assert record_kind(_record(kind=KIND_UNQUOTED)) == KIND_UNQUOTED


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (_record(), (STATUS_COMPARABLE, None)),
        (_record(kickoff=AS_OF + timedelta(days=1)), (STATUS_PENDING, REASON_PENDING)),
        (_record(kickoff=datetime(2026, 10, 4, 17)), (STATUS_MISSING, REASON_NAIVE_KICKOFF)),
        (_record(kind=KIND_UNQUOTED, closed=False), (STATUS_MISSING, REASON_NO_ENTRY_QUOTE)),
        (_record(side=None, closed=False), (STATUS_MISSING, REASON_NO_SIDE)),
        (_record(closed=False), (STATUS_MISSING, REASON_NO_CLOSE)),
        (
            _record(clv_method="legacy_v1"),
            (STATUS_MISSING, REASON_LEGACY_CLOSE),
        ),
        (
            _record(opening_no_vig_probability=None, clv_probability=None, clv_points=0.0),
            (STATUS_POINTS_ONLY, REASON_ENTRY_ONE_SIDED),
        ),
        (
            _record(clv_probability=None, clv_points=None, market="moneyline", line=None),
            (STATUS_MISSING, REASON_CLOSE_ONE_SIDED),
        ),
        (
            _record(
                closing_line=-4.0,
                clv_probability=None,
                clv_points=1.0,
                closing_no_vig_probability=0.48,
            ),
            (STATUS_POINTS_ONLY, REASON_LINE_MOVED),
        ),
    ],
)
def test_clv_status_reasons(record: BetRecord, expected: tuple[str, str | None]) -> None:
    assert clv_status(record, as_of_utc=AS_OF) == expected


def test_describe_statistics_and_reproducible_bootstrap() -> None:
    values = [0.01, 0.03, -0.02, 0.0, 0.04]
    stats = describe(values, bootstrap_samples=500, seed=7)
    assert stats["n"] == 5
    assert stats["mean"] == pytest.approx(0.012)
    assert stats["median"] == pytest.approx(0.01)
    assert (stats["share_positive"], stats["share_zero"], stats["share_negative"]) == (
        0.6,
        0.2,
        0.2,
    )
    assert stats["ci_low"] < stats["mean"] < stats["ci_high"]
    assert describe(values, bootstrap_samples=500, seed=7) == stats
    single = describe([0.02])
    assert single["n"] == 1 and single["stdev"] is None and single["ci_low"] is None
    assert describe([])["mean"] is None


def _ledger() -> list[BetRecord]:
    return [
        _record("test-g1", kind=KIND_BET, clv_probability=0.03, clv_points=0.5),
        _record("test-g2", clv_probability=-0.01, clv_points=-0.5),
        _record("test-g3", week=6, clv_probability=0.02, clv_points=0.0),
        _record("test-g4", week=6, closed=False),  # no close: missing
        _record(  # line moved: points only
            "test-g5",
            week=6,
            closing_line=-4.0,
            clv_probability=None,
            clv_points=1.0,
            closing_no_vig_probability=0.48,
        ),
        _record(  # pending: kicks off after as_of
            "test-g6", week=8, kickoff=AS_OF + timedelta(days=2)
        ),
        _record(  # moneyline: probability only
            "test-g1", market="moneyline", line=None, clv_points=None, clv_probability=0.01
        ),
        _record("test-g1", market="total", kind=KIND_QUOTED_PASS, side="over"),
        _record("test-g1", market="home_team_total", kind=KIND_UNQUOTED, closed=False),
    ]


def test_live_report_groups_cells_weeks_and_coverage() -> None:
    report = build_live_clv_report(_ledger(), as_of_utc=AS_OF, bootstrap_samples=200)
    assert report["population"] == "picks"
    assert report["records_read"] == 9
    assert report["record_kind_counts"] == {
        KIND_BET: 1,
        KIND_LEAN: 6,
        KIND_QUOTED_PASS: 1,
        KIND_UNQUOTED: 1,
    }
    assert report["records_in_population"] == 7

    overall = report["overall"]
    assert (overall["published"], overall["pending"], overall["eligible"]) == (7, 1, 6)
    prob = overall["no_vig_probability"]
    assert prob["n"] == 4  # g1, g2, g3, g1 moneyline
    assert prob["mean"] == pytest.approx((0.03 - 0.01 + 0.02 + 0.01) / 4)
    assert prob["mean_pp"] == pytest.approx(1.25)
    assert prob["share_positive"] == 0.75
    points = overall["line_points"]
    assert points["n"] == 4  # g1, g2, g3, g5 (moneyline has no points)
    assert points["mean"] == pytest.approx(0.25)
    coverage = overall["coverage"]
    assert coverage["missing_probability"] == 2
    assert coverage["missing_reasons"] == {REASON_LINE_MOVED: 1, REASON_NO_CLOSE: 1}
    assert coverage["closing_source"] == {"observations": 4}

    cells = report["by_segment_market"]
    assert len(cells) == 15  # every cell is present, even empty
    assert cells["FG/spread"]["no_vig_probability"]["n"] == 3
    assert cells["FG/moneyline"]["line_points"]["n"] == 0
    assert cells["1Q/total"]["published"] == 0
    assert cells["1Q/total"]["no_vig_probability"]["mean"] is None

    weeks = report["by_week"]
    assert list(weeks) == ["2026-W05", "2026-W06", "2026-W08"]
    assert weeks["2026-W06"]["coverage"]["missing_probability"] == 2
    assert weeks["2026-W08"]["pending"] == 1
    assert set(report["by_kind"]) == {KIND_BET, KIND_LEAN}

    again = build_live_clv_report(_ledger(), as_of_utc=AS_OF, bootstrap_samples=200)
    assert again["overall"] == overall


def test_populations_and_season_filter() -> None:
    bets = build_live_clv_report(_ledger(), as_of_utc=AS_OF, population="bets")
    assert bets["records_in_population"] == 1
    quoted = build_live_clv_report(_ledger(), as_of_utc=AS_OF, population="quoted")
    assert quoted["records_in_population"] == 8
    everything = build_live_clv_report(_ledger(), as_of_utc=AS_OF, population="all")
    assert everything["overall"]["coverage"]["missing_reasons"][REASON_NO_ENTRY_QUOTE] == 1
    other_season = build_live_clv_report(_ledger(), as_of_utc=AS_OF, season=2025)
    assert other_season["records_read"] == 0
    assert other_season["overall"]["no_vig_probability"]["n"] == 0
    with pytest.raises(ValueError):
        build_live_clv_report(_ledger(), as_of_utc=AS_OF, population="everything")
    with pytest.raises(ValueError):
        build_live_clv_report(_ledger(), as_of_utc=datetime(2026, 10, 20))


def test_dedupe_keeps_frozen_first_entry_per_cell() -> None:
    first = _record("test-g1", clv_probability=0.03)
    later = replace(
        first,
        bet_id="test-legacy-duplicate",
        published_at_utc=first.published_at_utc + timedelta(hours=2),
        clv_probability=-0.5,
    )
    report = build_live_clv_report([later, first], as_of_utc=AS_OF)
    assert report["records_after_dedupe"] == 1
    assert report["overall"]["no_vig_probability"]["mean"] == pytest.approx(0.03)


def test_ledger_summary_uses_compute_clv_summary_per_cell() -> None:
    summary = ledger_clv_summary(_ledger())
    assert summary["clv_method"] == CLV_METHOD
    assert summary["records_in_population"] == 7
    assert summary["overall"]["total_bets"] == 7
    # compute_clv_summary has no as_of: pending provisional closes count there.
    assert summary["overall"]["mean_clv_probability"] == pytest.approx(
        (0.03 - 0.01 + 0.02 + 0.02 + 0.01) / 5
    )
    assert len(summary["by_segment_market"]) == 15
    assert summary["by_segment_market"]["FG/moneyline"]["total_bets"] == 1
    with pytest.raises(ValueError):
        ledger_clv_summary(_ledger(), population="nope")


def test_read_ledger_records_never_creates_a_ledger(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_ledger_records(tmp_path)
    assert not (tmp_path / "tracking").exists()
    BetRecordStore(tmp_path).persist(tuple(_ledger()))
    records, source = read_ledger_records(tmp_path, season=2026)
    assert len(records) == 9
    assert source.endswith("bet_ledger.sqlite3")


class _FakeBlob:
    """TEST FIXTURE blob client: returns bytes or raises the given error."""

    def __init__(self, data: bytes | None = None, error: Exception | None = None) -> None:
        self._data, self._error = data, error

    def download_blob(self) -> _FakeBlob:
        if self._error is not None:
            raise self._error
        return self

    def readall(self) -> bytes:
        assert self._data is not None
        return self._data


class _FakeService:
    def __init__(self, blob: _FakeBlob) -> None:
        self._blob = blob

    def get_blob_client(self, container: str, name: str) -> _FakeBlob:
        assert name == BetRecordStore.LEDGER_BLOB
        return self._blob


def _blob_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, blob: _FakeBlob | None
) -> BetRecordStore:
    monkeypatch.setenv("AzureWebJobsStorage__accountName", "testfixtureaccount")
    monkeypatch.setenv("GBSV_NFL_BLOB_CONTAINER", "test-fixture")
    store = BetRecordStore(tmp_path)
    clients = None if blob is None else (_FakeService(blob), "test-fixture")
    monkeypatch.setattr(store, "_get_blob_clients", lambda: clients)
    return store


def test_strict_blob_read_never_falls_back_to_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from azure.core.exceptions import ResourceNotFoundError, ServiceRequestError

    # A local ledger exists, but a blob failure must never be answered from it.
    local = tmp_path / "local"
    BetRecordStore(local).persist(tuple(_ledger()))
    local_path = BetRecordStore(local).local_path
    before = local_path.read_bytes()

    missing = _blob_store(monkeypatch, local, _FakeBlob(error=ResourceNotFoundError("gone")))
    with pytest.raises(FileNotFoundError):
        missing.read_records_strict()
    failing = _blob_store(monkeypatch, local, _FakeBlob(error=ServiceRequestError("down")))
    with pytest.raises(ServiceRequestError):
        failing.read_records_strict()
    no_clients = _blob_store(monkeypatch, local, None)
    with pytest.raises(RuntimeError):
        no_clients.read_records_strict()
    assert local_path.read_bytes() == before

    # A good blob is read read-only from its own copy and labelled as the blob.
    blob = _blob_store(monkeypatch, tmp_path / "other", _FakeBlob(data=before))
    records, source = blob.read_records_strict(season=2026)
    assert len(records) == 9 and source == f"blob:{BetRecordStore.LEDGER_BLOB}"
    assert not (tmp_path / "other" / "tracking").exists()


def test_strict_read_does_not_create_a_schema(tmp_path: Path) -> None:
    import sqlite3

    store = BetRecordStore(tmp_path)
    store.local_path.parent.mkdir(parents=True)
    sqlite3.connect(store.local_path).close()  # TEST FIXTURE: empty file, no bet_records
    with pytest.raises(sqlite3.OperationalError):
        store.read_records_strict()
    connection = sqlite3.connect(store.local_path)
    tables = connection.execute("SELECT name FROM sqlite_master").fetchall()
    connection.close()
    assert tables == []


def test_markdown_rendering_lists_groups_and_reasons() -> None:
    report = build_live_clv_report(_ledger(), as_of_utc=AS_OF, bootstrap_samples=100)
    text = render_markdown(report)
    assert text.startswith("# Live CLV (bet ledger)")
    assert "| FG/spread |" in text and "| 2026-W06 |" in text
    assert f"- {REASON_NO_CLOSE}: 1" in text
    empty = render_markdown(build_live_clv_report([], as_of_utc=AS_OF))
    assert "- none" in empty
