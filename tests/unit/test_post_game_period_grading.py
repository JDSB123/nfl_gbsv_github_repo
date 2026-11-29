"""Production ledger grading of 1H/1Q records from nflverse play-by-play.

Every game, score, bet record and play-by-play box below is a synthetic TEST FIXTURE.
None of it is production data; the ledger lives only in pytest's tmp_path.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import function_app
from gbsv_nfl.canonical.events import canonical_scheduled_game_id
from gbsv_nfl.domain.markets import Segment
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.evaluation.realized_outcomes import (
    REASON_INCONSISTENT,
    REASON_NO_PBP,
    REASON_NO_Q1_END,
    REASON_PBP_FETCH_FAILED,
    build_realized_outcomes,
)
from gbsv_nfl.pipeline import model_pipeline, post_game
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.nflverse_pbp import PeriodBoxScore
from gbsv_nfl.tracking.grading import grade_game_bets
from gbsv_nfl.tracking.ledger import GRADING_METHOD, BetRecord, BetRecordStore

KICKOFF = datetime(2026, 10, 4, 17, 0, tzinfo=UTC)
RUN_1 = KICKOFF + timedelta(hours=6)  # pbp typically not published yet
RUN_LATER = KICKOFF + timedelta(days=20)  # outside the 10-day FG lookback window
EVENT_ID = "2026_05_PHI_CHI"  # TEST FIXTURE nflverse provider event id
GAME_ID = canonical_scheduled_game_id(
    season=2026, season_type="REG", week=5, home_team="CHI", away_team="PHI"
)
# TEST FIXTURE final: CHI 27 - PHI 7; 1H 10-7; 1Q 7-0.
FG = (27, 7)


def _schedule_record(
    *, home_score: int | None = FG[0], away_score: int | None = FG[1]
) -> NflverseScheduleRecord:
    """TEST FIXTURE schedule row with only the fields grading reads."""
    final = home_score is not None and away_score is not None
    game = CanonicalGame(
        game_id=GAME_ID,
        season=2026,
        season_type="REG",
        week=5,
        scheduled_start_utc=KICKOFF,
        home_team_id="CHI",
        away_team_id="PHI",
        status=GameStatus.FINAL if final else GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 1, tzinfo=UTC),
    )
    return cast(
        NflverseScheduleRecord,
        SimpleNamespace(
            game=game,
            provider_mapping=SimpleNamespace(provider_event_id=EVENT_ID),
            home_score=home_score,
            away_score=away_score,
            raw_payload_ref="test-fixture/schedule.csv",
        ),
    )


def _box(
    *,
    q1: tuple[int | None, int | None] = (7, 0),
    h1: tuple[int | None, int | None] = (10, 7),
    home: str = "CHI",
    away: str = "PHI",
) -> PeriodBoxScore:
    """TEST FIXTURE pbp end-of-quarter box."""
    return PeriodBoxScore(
        provider_game_id=EVENT_ID,
        season=2026,
        week=5,
        home_team_id=home,
        away_team_id=away,
        home_score_1q=q1[0],
        away_score_1q=q1[1],
        home_score_1h=h1[0],
        away_score_1h=h1[1],
        raw_payload_ref="raw/provider=nflverse_pbp/test-fixture.csv.gz",
        source_quality_flags=("test_fixture",),
    )


def _bet(segment: str, market: str, side: str | None, line: float | None, **kw: Any) -> BetRecord:
    """TEST FIXTURE paper bet with no closable quote (so no observation reads)."""
    base: dict[str, Any] = {
        "bet_id": f"fixture-{segment}-{market}",
        "game_id": GAME_ID,
        "season": 2026,
        "week": 5,
        "home_team_id": "CHI",
        "away_team_id": "PHI",
        "kickoff_utc": KICKOFF,
        "segment": segment,
        "market": market,
        "published_at_utc": KICKOFF - timedelta(hours=3),
        "model_probability": 0.55,
        "model_family": "fixture",
        "bookmaker": "N/A",
        "line": line,
        "american_price": None,
        "implied_probability_book": None,
        "edge": None,
        "stake_policy": "PASS",
        "stake_amount": None,
        "stake_type": "paper",
        "block_reason": "test fixture",
        "selection_side": side,
    }
    base.update(kw)
    return BetRecord(**base)


def _ledger_fixture() -> tuple[BetRecord, ...]:
    return (
        _bet("FG", "spread", "home", -3.5),  # 27 - 3.5 > 7: win
        _bet("1H", "spread", "home", -3.5),  # 10 - 3.5 = 6.5 < 7: loss
        _bet("1H", "total", "over", 16.5),  # 17 > 16.5: win
        _bet("1Q", "moneyline", "away", None),  # PHI 0 - 7: loss
        _bet("1Q", "home_team_total", "under", 7.0),  # 7 == 7: push
    )


class _Fetcher:
    """Counts calls; returns the boxes given, or raises the error given."""

    def __init__(self, boxes: Sequence[PeriodBoxScore] = (), error: Exception | None = None):
        self.boxes = tuple(boxes)
        self.error = error
        self.calls: list[int] = []

    def __call__(self, season: int) -> Sequence[PeriodBoxScore]:
        self.calls.append(season)
        if self.error is not None:
            raise self.error
        return self.boxes


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, Any]]:
    """Local (no blob) ledger plus a patched schedule; returns a run(...) helper."""
    monkeypatch.delenv("AzureWebJobsStorage__accountName", raising=False)
    monkeypatch.delenv("GBSV_NFL_BLOB_CONTAINER", raising=False)
    schedule = SimpleNamespace(records=(_schedule_record(),))
    monkeypatch.setattr(
        post_game, "NflverseSchedules", lambda _raw: MagicMock(fetch=lambda _s: schedule)
    )
    obs_store = MagicMock()
    obs_store.iter_between_utc.side_effect = lambda *a, **k: iter(())
    monkeypatch.setattr(post_game, "create_observation_store", lambda _d: obs_store)

    def run(fetcher: _Fetcher, *, now: datetime = RUN_1, **kw: Any) -> dict[str, Any]:
        return post_game.enrich_completed_games(
            tmp_path,
            season=2026,
            lookback_days=10,
            fetch_period_boxes=fetcher,
            now_utc=now,
            **kw,
        )

    return run


def _records(tmp_path: Path) -> dict[str, BetRecord]:
    return {record.bet_id: record for record in BetRecordStore(tmp_path).all()}


def test_period_grading_happy_path(tmp_path: Path, env: Callable[..., dict[str, Any]]) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())
    fetcher = _Fetcher([_box()])

    result = env(fetcher)

    assert fetcher.calls == [2026]
    records = _records(tmp_path)
    expected = {
        "fixture-FG-spread": ("win", 27, 7),
        "fixture-1H-spread": ("loss", 10, 7),
        "fixture-1H-total": ("win", 10, 7),
        "fixture-1Q-moneyline": ("loss", 7, 0),
        "fixture-1Q-home_team_total": ("push", 7, 0),
    }
    for bet_id, (outcome, seg_home, seg_away) in expected.items():
        record = records[bet_id]
        assert record.result == outcome, bet_id
        assert (record.result_segment_home, record.result_segment_away) == (seg_home, seg_away)
        assert (record.result_home_score, record.result_away_score) == FG
        assert record.grading_method == GRADING_METHOD
        assert record.graded_at_utc is not None and record.graded_at_utc.tzinfo is not None
    assert result["fg_bets_graded"] == 1
    assert result["period_bets_graded"] == 4
    assert result["bets_graded"] == 5
    period = result["period_grading"]
    assert period["pbp_fetch"]["status"] == "ok"
    assert period["bets_graded"] == {"1H": 2, "1Q": 2}
    assert period["games_graded"] == 1
    assert period["ungraded_records"] == {"1H": 0, "1Q": 0}
    assert period["ungraded_games"] == []


def test_fg_grading_identical_with_and_without_period_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: Callable[..., dict[str, Any]]
) -> None:
    other = tmp_path / "other"
    BetRecordStore(tmp_path).persist(_ledger_fixture())
    BetRecordStore(other).persist(_ledger_fixture())

    env(_Fetcher([_box()]))
    disabled = _Fetcher([_box()])
    result = post_game.enrich_completed_games(
        other,
        season=2026,
        lookback_days=10,
        grade_periods=False,
        fetch_period_boxes=disabled,
        now_utc=RUN_1,
    )

    assert disabled.calls == []
    assert result["period_grading"]["enabled"] is False
    with_periods = _records(tmp_path)["fixture-FG-spread"].to_dict()
    without_periods = _records(other)["fixture-FG-spread"].to_dict()
    # FG grading keeps its own wall-clock graded_at; every graded field matches.
    assert with_periods.pop("graded_at_utc") and without_periods.pop("graded_at_utc")
    assert with_periods == without_periods
    assert with_periods["result"] == "win"
    assert all(
        record.result is None
        for bet_id, record in _records(other).items()
        if bet_id != "fixture-FG-spread"
    )


def test_pbp_missing_then_appearing_on_later_run(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())

    first = env(_Fetcher([]), now=RUN_1)

    records = _records(tmp_path)
    assert records["fixture-FG-spread"].result == "win"
    fg_graded_at = records["fixture-FG-spread"].graded_at_utc
    assert all(r.result is None for r in records.values() if r.segment != "FG")
    period = first["period_grading"]
    assert period["ungraded_records"] == {"1H": 2, "1Q": 2}
    assert period["ungraded_reasons"] == {"1H": {REASON_NO_PBP: 1}, "1Q": {REASON_NO_PBP: 1}}
    assert {row["reason"] for row in period["ungraded_games"]} == {REASON_NO_PBP}
    assert {row["game_id"] for row in period["ungraded_games"]} == {GAME_ID}

    # 20 days later the game is outside the FG lookback window, but its period
    # records are still ungraded, so the run revisits it once pbp is published.
    later = _Fetcher([_box()])
    second = env(later, now=RUN_LATER)

    assert later.calls == [2026]
    assert second["games_processed"] == 0  # FG window is empty
    assert second["period_bets_graded"] == 4
    records = _records(tmp_path)
    assert all(r.result is not None for r in records.values())
    assert records["fixture-FG-spread"].graded_at_utc == fg_graded_at
    assert records["fixture-1H-spread"].graded_at_utc == RUN_LATER


def test_inconsistent_half_left_ungraded_quarter_still_graded(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())
    # TEST FIXTURE: 1H away score 9 exceeds the FG away final 7.
    result = env(_Fetcher([_box(h1=(10, 9))]))

    records = _records(tmp_path)
    assert records["fixture-1H-spread"].result is None
    assert records["fixture-1H-total"].result is None
    assert records["fixture-1Q-moneyline"].result == "loss"
    period = result["period_grading"]
    assert period["ungraded_reasons"]["1H"] == {REASON_INCONSISTENT: 1}
    assert period["ungraded_records"] == {"1H": 2, "1Q": 0}
    assert period["bets_graded"] == {"1H": 0, "1Q": 2}


def test_missing_quarter_end_leaves_only_that_period_ungraded(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())
    result = env(_Fetcher([_box(q1=(None, None))]))

    records = _records(tmp_path)
    assert records["fixture-1Q-moneyline"].result is None
    assert records["fixture-1H-total"].result == "win"
    assert result["period_grading"]["ungraded_reasons"]["1Q"] == {REASON_NO_Q1_END: 1}


def test_pbp_fetch_failure_leaves_fg_grading_intact(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())
    failing = _Fetcher(error=ConnectionError("TEST FIXTURE: release download refused"))

    result = env(failing)

    assert failing.calls == [2026]
    records = _records(tmp_path)
    assert records["fixture-FG-spread"].result == "win"
    assert all(r.result is None for r in records.values() if r.segment != "FG")
    assert result["fg_bets_graded"] == 1 and result["period_bets_graded"] == 0
    period = result["period_grading"]
    assert period["pbp_fetch"]["status"] == "failed"
    assert period["pbp_fetch"]["errors"][0]["provider"] == "nflverse_pbp"
    assert "ConnectionError" in period["pbp_fetch"]["errors"][0]["error"]
    assert period["ungraded_reasons"] == {
        "1H": {REASON_PBP_FETCH_FAILED: 1},
        "1Q": {REASON_PBP_FETCH_FAILED: 1},
    }
    assert "error" not in period


def test_unexpected_period_failure_is_reported_not_raised(
    tmp_path: Path, env: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())

    def broken(*_a: object, **_k: object) -> None:
        raise RuntimeError("TEST FIXTURE: outcome build broke")

    monkeypatch.setattr(post_game, "load_realized_outcomes", broken)
    result = env(_Fetcher([_box()]))

    assert _records(tmp_path)["fixture-FG-spread"].result == "win"
    assert "outcome build broke" in result["period_grading"]["error"]


def test_second_run_changes_nothing_and_skips_fetch(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())
    env(_Fetcher([_box()]))
    before = {bet_id: r.to_dict() for bet_id, r in _records(tmp_path).items()}

    again = _Fetcher([_box()])
    result = env(again, now=RUN_1 + timedelta(hours=1))

    assert again.calls == []  # nothing pending: the pbp file is not downloaded
    assert result["bets_graded"] == 0
    assert result["period_grading"]["pbp_fetch"] == {"status": "not_needed"}
    assert result["period_grading"]["games_with_pending_records"] == 0
    after = {bet_id: r.to_dict() for bet_id, r in _records(tmp_path).items()}
    assert after == before


def test_existing_results_never_overwritten(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    graded_at = KICKOFF + timedelta(hours=4)
    legacy = _bet(
        "1H", "spread", "home", -3.5, result="win", won=True, graded_at_utc=graded_at
    )  # legacy result (no grading method); pbp would say "loss"
    current = _bet(
        "1Q",
        "moneyline",
        "away",
        None,
        result="win",
        won=True,
        graded_at_utc=graded_at,
        grading_method=GRADING_METHOD,
    )  # graded under the current rule; pbp would say "loss"
    pending = _bet("1H", "total", "over", 16.5)
    BetRecordStore(tmp_path).persist((legacy, current, pending))

    result = env(_Fetcher([_box()]))

    records = _records(tmp_path)
    assert records[legacy.bet_id].to_dict() == legacy.to_dict()
    assert records[current.bet_id].to_dict() == current.to_dict()
    assert records[pending.bet_id].result == "win"
    period = result["period_grading"]
    assert period["records_with_prior_result_untouched"] == 1
    assert period["pending_records"] == {"1H": 1, "1Q": 0}


def test_no_pending_period_records_means_no_fetch(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    unrecorded = _bet("1Q", "spread", None, -0.5)  # side never recorded: never gradeable
    BetRecordStore(tmp_path).persist((_bet("FG", "total", "under", 40.5), unrecorded))
    fetcher = _Fetcher([_box()])

    result = env(fetcher)

    assert fetcher.calls == []
    period = result["period_grading"]
    assert period["pbp_fetch"] == {"status": "not_needed"}
    assert period["records_side_unrecorded"] == 1
    assert _records(tmp_path)["fixture-FG-total"].result == "win"  # 34 < 40.5


def test_team_mismatch_box_does_not_grade(
    tmp_path: Path, env: Callable[..., dict[str, Any]]
) -> None:
    BetRecordStore(tmp_path).persist(_ledger_fixture())
    result = env(_Fetcher([_box(home="PHI", away="CHI")]))

    assert all(r.result is None for r in _records(tmp_path).values() if r.segment != "FG")
    assert result["period_bets_graded"] == 0


def test_no_final_games_returns_without_ledger_or_pbp(
    tmp_path: Path, env: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    schedule = SimpleNamespace(records=(_schedule_record(home_score=None, away_score=None),))
    monkeypatch.setattr(
        post_game, "NflverseSchedules", lambda _raw: MagicMock(fetch=lambda _s: schedule)
    )
    fetcher = _Fetcher([_box()])

    result = env(fetcher)

    assert fetcher.calls == []
    assert result["bets_graded"] == 0 and result["games_processed"] == 0
    assert result["period_grading"]["pbp_fetch"] == {"status": "not_needed"}


def test_naive_now_rejected(tmp_path: Path, env: Callable[..., dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        env(_Fetcher(), now=datetime(2026, 10, 5, 0, 0))


def test_grade_game_bets_segment_filter_and_no_regrade(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    legacy = _bet("1H", "total", "over", 16.5, result="loss", won=False)
    store.persist((legacy, _bet("FG", "spread", "home", -3.5), _bet("1Q", "total", "over", 6.5)))

    count = grade_game_bets(
        tmp_path,
        game_id=GAME_ID,
        fg_home=27,
        fg_away=7,
        h1_home=10,
        h1_away=7,
        q1_home=7,
        q1_away=0,
        segments=(Segment.FIRST_HALF, Segment.FIRST_QUARTER),
        regrade_legacy=False,
        graded_at_utc=RUN_1,
    )

    records = _records(tmp_path)
    assert count == 1
    assert records["fixture-FG-spread"].result is None
    assert records["fixture-1Q-total"].result == "win"
    assert records[legacy.bet_id].to_dict() == legacy.to_dict()


def test_realized_outcomes_reports_reasons_per_game() -> None:
    realized = build_realized_outcomes([_schedule_record()], [_box(h1=(10, 9))], seasons=[2026])

    assert realized.missing_reasons_by_game == {GAME_ID: {"1H": REASON_INCONSISTENT}}
    assert "missing_reasons_by_game" not in realized.summary()


def test_period_grading_wired_only_in_dedicated_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_enrich(_data_dir: Path, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(post_game, "enrich_completed_games", fake_enrich)
    timer: Any = function_app.post_game_enrichment_timer
    fn = getattr(timer, "_function", None)
    (fn.get_user_function() if fn is not None else timer)(None)

    assert len(calls) == 1 and calls[0]["grade_periods"] is True
    # The in-pipeline run (after training, memory-tight) leaves periods to the timer.
    assert "grade_periods=False" in inspect.getsource(model_pipeline.run_model_pipeline)


class _FakeBlob:
    """TEST FIXTURE in-memory blob (ledger + lock)."""

    def __init__(self, service: _FakeBlobService, name: str) -> None:
        self.service, self.name = service, name

    def download_blob(self) -> SimpleNamespace:
        data = self.service.data[self.name]
        return SimpleNamespace(readall=lambda: data)

    def upload_blob(self, data: bytes, overwrite: bool = False) -> None:
        self.service.uploads += 1
        self.service.data[self.name] = data


class _FakeBlobService:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.uploads = 0
        self.lock_held = False

    def get_blob_client(self, _container: str, name: str) -> _FakeBlob:
        return _FakeBlob(self, name)


@pytest.mark.parametrize("pbp_fails", [False, True])
def test_blob_ledger_fg_uploaded_before_pbp_fetch_outside_lock(
    tmp_path: Path,
    env: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    pbp_fails: bool,
) -> None:
    seed = BetRecordStore(tmp_path / "seed")
    seed.persist(_ledger_fixture())
    service = _FakeBlobService()
    service.data[BetRecordStore.LEDGER_BLOB] = seed.local_path.read_bytes()

    class _Lock:
        def __init__(self, *_a: object, **_k: object) -> None:
            pass

        def acquire(self, wait: bool = False, wait_timeout_seconds: int = 10) -> bool:
            assert not service.lock_held
            service.lock_held = True
            return True

        def release(self) -> None:
            service.lock_held = False

    monkeypatch.setattr("gbsv_nfl.concurrency.locks.DistributedLock", _Lock)
    monkeypatch.setattr(BetRecordStore, "_blob_configured", lambda self: True)
    monkeypatch.setattr(BetRecordStore, "_get_blob_clients", lambda self: (service, "c"))

    def blob_records() -> dict[str, BetRecord]:
        check = tmp_path / f"check-{service.uploads}-{len(seen_at_fetch)}"
        check.mkdir(exist_ok=True)
        path = check / "ledger.sqlite3"
        path.write_bytes(service.data[BetRecordStore.LEDGER_BLOB])
        connection = sqlite3.connect(path)
        try:
            rows = connection.execute("SELECT record_json FROM bet_records").fetchall()
        finally:
            connection.close()
        return {r.bet_id: r for r in (BetRecord.from_dict(json.loads(row[0])) for row in rows)}

    seen_at_fetch: dict[str, object] = {}

    def fetch(_season: int) -> Sequence[PeriodBoxScore]:
        seen_at_fetch["lock_held"] = service.lock_held
        seen_at_fetch["fg"] = blob_records()["fixture-FG-spread"].result
        if pbp_fails:
            raise TimeoutError("TEST FIXTURE: pbp download timed out")
        return (_box(),)

    result = post_game.enrich_completed_games(
        tmp_path / "worker",
        season=2026,
        lookback_days=10,
        fetch_period_boxes=fetch,
        now_utc=RUN_1,
    )

    # FG grades were uploaded and the ledger lock released before the pbp download.
    assert seen_at_fetch == {"lock_held": False, "fg": "win"}
    records = blob_records()
    assert records["fixture-FG-spread"].result == "win"
    if pbp_fails:
        assert service.uploads == 1
        assert all(r.result is None for r in records.values() if r.segment != "FG")
        assert result["period_grading"]["pbp_fetch"]["status"] == "failed"
    else:
        assert service.uploads == 2
        assert all(r.result is not None for r in records.values())
    assert not service.lock_held
