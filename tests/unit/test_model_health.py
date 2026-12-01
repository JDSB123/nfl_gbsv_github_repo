"""Live model health report on SYNTHETIC TEST-ONLY ledger records and archived boards."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from synthetic_refit_data import FakeBlobStore

from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.tracking import fire_status as fs
from gbsv_nfl.tracking import model_health as mh
from gbsv_nfl.tracking.ledger import CLV_METHOD, GRADING_METHOD, BetRecord

NOW = datetime(2026, 12, 1, 12, 5, tzinfo=UTC)


def _record(
    game: str,
    *,
    segment: str = "FG",
    market: str = "spread",
    side: str = "home",
    published: datetime,
    kickoff: datetime,
    clv: float | None = 0.01,
    won: bool | None = True,
    opening: float = 0.5,
    closing: float | None = None,
    closing_line: float | None = None,
    line: float | None = None,
    grading_method: str | None = GRADING_METHOD,
    scores: tuple[int, int] | None = (24, 20),
    week: int = 10,
    season: int = 2026,
    graded: bool = True,
) -> BetRecord:
    return BetRecord(
        bet_id=f"{game}-{segment}-{market}",
        game_id=game,
        season=season,
        week=week,
        home_team_id="HOM",
        away_team_id="AWY",
        kickoff_utc=kickoff,
        segment=segment,
        market=market,
        published_at_utc=published,
        model_probability=None,
        model_family="stats",
        bookmaker="pinnacle",
        line=line if line is not None else (closing_line if closing_line is not None else -3.0),
        american_price=-110,
        implied_probability_book=0.524,
        edge=None,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
        closing_bookmaker="pinnacle",
        closing_line=closing_line,
        closing_american_price=-115,
        closing_timestamp_utc=kickoff - timedelta(minutes=5),
        result=("win" if won else "loss") if graded and won is not None else None,
        result_home_score=scores[0] if scores else None,
        result_away_score=scores[1] if scores else None,
        clv_probability=clv,
        won=won if graded else None,
        selection_side=side,
        opening_no_vig_probability=opening,
        closing_no_vig_probability=closing if closing is not None else opening + (clv or 0.0),
        clv_method=CLV_METHOD,
        grading_method=grading_method if graded else None,
    )


def _board(ts: datetime, games: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "generated_at_utc": ts.isoformat(),
        "games": games,
        "coefficients": {"x": 1},
        "coefficient_version": "0",
    }


def _game(
    game: str, kickoff: datetime, fires: dict[str, Any], seg: dict[str, Any] | None = None
) -> Any:
    return {
        "game": {"game_id": game, "kickoff_utc": kickoff.isoformat()},
        "preview": {
            "predicted_margin": 6.0,
            "predicted_total": 47.0,
            "fire_ratings": fires,
            "segments": {"1H": {"fire_ratings": seg or {}}},
        },
        "cells": [{"quote_timestamp_utc": (NOW - timedelta(hours=1)).isoformat()}],
    }


def _fire(rating: int | None, side: str, edge: float = 0.05) -> dict[str, Any]:
    return {"rating": rating, "side": side, "edge_prob": edge, "status": "RESEARCH_ONLY"}


def _put_board(store: FakeBlobStore, board: dict[str, Any], ts: datetime) -> None:
    name = f"predictions/model=v1/run={ts.strftime('%Y%m%dT%H%M%SZ')}/board.json"
    store.upload_blob(name, json.dumps(board).encode())


def _list(store: FakeBlobStore) -> Any:
    return lambda prefix: [
        n for n in store.blobs if n.startswith(prefix) and n.endswith("board.json")
    ]


def _setup() -> tuple[FakeBlobStore, list[BetRecord]]:
    store = FakeBlobStore()
    published = datetime(2026, 11, 20, 15, 0, 0, 123456, tzinfo=UTC)
    kickoff = datetime(2026, 11, 23, 18, tzinfo=UTC)
    records = [
        # board fire on home: the ledger's primary side is home -> CLV as is
        _record("g1", published=published, kickoff=kickoff, clv=0.02, won=True, closing_line=-4.0),
        # board fire on away: the ledger recorded home -> CLV and outcome flip
        _record(
            "g2",
            published=published,
            kickoff=kickoff,
            clv=0.03,
            won=True,
            opening=0.6,
            scores=(30, 10),
            closing_line=-7.0,
        ),
        # no fire (rating None) but an edge: calibration only
        _record("g3", market="total", side="over", published=published, kickoff=kickoff),
        # 1H moneyline fire
        _record("g1", segment="1H", market="moneyline", published=published, kickoff=kickoff),
        # pending (kickoff in the future): counted, never settled
        _record("g4", published=published, kickoff=NOW + timedelta(days=2), clv=None, won=None),
        # graded later than the lag allows: FG grading breach
        _record(
            "g5",
            published=published,
            kickoff=NOW - timedelta(days=4),
            clv=None,
            won=None,
            graded=False,
            week=12,
        ),
    ]
    stamp = published.replace(microsecond=0)
    board = _board(
        stamp,
        [
            _game(
                "g1",
                kickoff,
                {"spread": _fire(3, "home_cover")},
                {"moneyline": _fire(2, "home_ml")},
            ),
            _game("g2", kickoff, {"spread": _fire(4, "away_cover", 0.08)}),
            _game("g3", kickoff, {"total": _fire(None, "over", -0.01)}),
            _game("g4", NOW + timedelta(days=2), {"spread": _fire(2, "home_cover")}),
            _game("g5", NOW - timedelta(days=4), {"spread": _fire(2, "home_cover")}),
        ],
    )
    _put_board(store, board, stamp)
    store.upload_blob(
        mh.LATEST_BOARD_BLOB, json.dumps(_board(NOW - timedelta(hours=2), board["games"])).encode()
    )
    return store, records


def _run(store: FakeBlobStore, records: list[BetRecord], **kw: Any) -> dict[str, Any]:
    return mh.run_model_health(
        store,
        season=2026,
        now=NOW,
        read_records=lambda s: [r for r in records if r.season == s],
        list_names=_list(store),
        **kw,
    )


def test_fire_attribution_signs_clv_to_the_fire_side() -> None:
    store, records = _setup()
    report = _run(store, records)
    spread = report["cells"]["FG/spread"]
    assert spread["first_entries"] == 4 and spread["attributed"] == 4
    fires = spread["fires"]
    assert fires["n"] == 4
    assert fires["clv_probability"]["n"] == 2
    assert fires["clv_probability"]["mean"] == pytest.approx((0.02 - 0.03) / 2)
    # g1 home fire won; g2 away fire lost (the home side recorded in the ledger won)
    assert fires["n_graded"] == 2 and fires["hit_rate"] == 0.5
    assert fires["flat_roi_at_no_vig_close"] == pytest.approx(((1 / 0.52 - 1) + -1.0) / 2)
    assert spread["by_rating"]["4"]["n"] == 1 and spread["by_rating"]["5"]["n"] == 0
    assert "kickoff after as_of; close not final" in spread["fires"]["missing_clv_reasons"]
    ml = report["cells"]["1H/moneyline"]["fires"]
    assert ml["n"] == 1 and ml["clv_probability"]["n"] == 1
    assert set(report["cells"]) == set(fs.CELLS)


def test_calibration_and_projection_mae() -> None:
    store, records = _setup()
    report = _run(store, records)
    cal = report["cells"]["FG/spread"]["calibration"]
    assert cal["n"] == 2  # settled, graded, rated
    assert cal["log_loss_market_entry"] > 0 and "approximation" in cal
    total = report["cells"]["FG/total"]["calibration"]
    assert total["n"] == 1  # an unrated side with a published edge still counts
    mae = report["fg_projection_mae_vs_close"]["margin"]
    # g1: pred 6 vs final +4 (close home -4 -> margin 4); g2: pred 6 vs final +20 (close 7)
    assert mae["n"] == 2
    assert mae["mae_model"] == pytest.approx((2 + 14) / 2)
    assert mae["mae_close"] == pytest.approx((0 + 13) / 2)


def test_breaches_log_warning_and_files_are_written(caplog: pytest.LogCaptureFixture) -> None:
    store, records = _setup()
    with caplog.at_level(logging.INFO, logger="gbsv_nfl.tracking.model_health"):
        report = _run(store, records)
    assert "FG_GRADING_LAG" in report["breaches"] and report["status"] == "BREACH"
    lines = [r for r in caplog.records if r.getMessage().startswith(mh.LOG_TAG)]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING
    assert "status=BREACH" in lines[0].getMessage()
    latest = json.loads(store.blobs[mh.LATEST_BLOB])
    assert latest["schema"] == mh.HEALTH_SCHEMA and latest["boards_opened"] == 1
    assert any(n.startswith(mh.HISTORY_PREFIX) for n in store.blobs)
    status = json.loads(store.blobs[fs.STATUS_BLOB])
    assert status["rule_id"] == fs.RULE_ID and set(status["cells"]) == set(fs.CELLS)
    # Today's evidence (a handful of fires): FIRE_RESEARCH everywhere.
    assert {c["status"] for c in status["cells"].values()} == {fs.RESEARCH}
    assert fs.load_statuses(store)["cells"]["FG/spread"]["status"] == fs.RESEARCH
    # Second run reuses the frozen attribution (no board reopened).
    again = _run(store, records)
    assert again["boards_opened"] == 0
    assert again["cells"]["FG/spread"]["fires"]["n"] == 4


def test_ok_report_logs_info(caplog: pytest.LogCaptureFixture) -> None:
    store = FakeBlobStore()
    store.upload_blob(
        mh.LATEST_BOARD_BLOB, json.dumps(_board(NOW - timedelta(hours=1), [])).encode()
    )
    with caplog.at_level(logging.INFO, logger="gbsv_nfl.tracking.model_health"):
        report = _run(store, [])
    assert report["status"] == "OK" and report["breaches"] == []
    line = next(r for r in caplog.records if r.getMessage().startswith(mh.LOG_TAG))
    assert line.levelno == logging.INFO


def test_freshness_breaches() -> None:
    kickoff_soon = NOW + timedelta(days=1)
    stale = _board(
        NOW - timedelta(hours=9),
        [
            {
                "game": {"game_id": "g", "kickoff_utc": kickoff_soon.isoformat()},
                "cells": [{"quote_timestamp_utc": (NOW - timedelta(hours=30)).isoformat()}],
            }
        ],
    )
    report = mh.compute_health(
        season=2026, records=[], attributions={}, latest_board=stale, now=NOW
    )
    assert {"STALE_BOARD", "STALE_ODDS"} <= set(report["breaches"])
    none = mh.compute_health(season=2026, records=[], attributions={}, latest_board=None, now=NOW)
    assert "NO_BOARD" in none["breaches"]
    err = mh.compute_health(
        season=2026, records=[], attributions={}, latest_board=stale, now=NOW, ledger_error="x"
    )
    assert "LEDGER_UNAVAILABLE" in err["breaches"]


def test_live_suspension_and_calibration_breaches() -> None:
    kickoff = NOW - timedelta(days=1)
    records, attributions = [], {}
    for i in range(120):
        r = _record(
            f"s{i}",
            published=kickoff - timedelta(days=2),
            kickoff=kickoff,
            clv=-0.02 - 0.001 * (i % 3),
            won=False,
            opening=0.5,
            week=1 + i % 12,
        )
        records.append(r)
        attributions[f"s{i}|FG|spread"] = {
            "board_found": True,
            "fire": {"rating": 3, "side": "home", "edge_prob": 0.3},
        }
    report = mh.compute_health(
        season=2026,
        records=records,
        attributions=attributions,
        latest_board=_board(NOW, []),
        now=NOW,
        holdout={"FG/spread": fs.SUPPORTS},
    )
    assert report["cells"]["FG/spread"]["fire_status"]["status"] == fs.SUSPENDED
    assert "FIRE_SUSPENDED:FG/spread" in report["breaches"]
    assert "CALIBRATION_WORSE_THAN_MARKET:FG/spread" in report["breaches"]
    assert mh.status_file(report)["cells"]["FG/spread"]["status"] == fs.SUSPENDED


def test_holdout_support_is_for_the_served_coefficient_version() -> None:
    store = FakeBlobStore()
    assert mh.holdout_support(store, "0") == {}
    evaluation = {
        "active_version": "0",
        "market_evidence": {"active": {"FG/spread": {"verdict": "SUPPORTS"}}},
    }
    store.upload_blob("models/registry/v/evaluation.json", json.dumps(evaluation).encode())
    latest = {
        "evaluation_path": "models/registry/v/evaluation.json",
        "active_version_at_evaluation": "0",
    }
    store.upload_blob(reg.LATEST_CANDIDATE_BLOB, json.dumps(latest).encode())
    assert mh.holdout_support(store, "0") == {"FG/spread": "SUPPORTS"}
    # The board serves another version (registry off / invalid / last good): no support.
    assert mh.holdout_support(store, "refit-v3") == {}
    assert mh.holdout_support(store, None) == {}
    # The pointer says v3 but the board still serves 0: evaluated against 0 -> supported.
    pointer = {"version": "refit-v3"}
    store.upload_blob(reg.ACTIVE_POINTER_BLOB, json.dumps(pointer).encode())
    assert mh.holdout_support(store, "0") == {"FG/spread": "SUPPORTS"}
    evaluation["active_version"] = "refit-old"  # latest.json and evaluation disagree
    store.upload_blob("models/registry/v/evaluation.json", json.dumps(evaluation).encode())
    assert mh.holdout_support(store, "0") == {}
    latest["active_version_at_evaluation"] = "refit-old"
    store.upload_blob(reg.LATEST_CANDIDATE_BLOB, json.dumps(latest).encode())
    assert mh.holdout_support(store, "0") == {}
    store.fail_reads = OSError("down")
    assert mh.holdout_support(store, "refit-old") == {}


def test_run_passes_the_board_served_version_to_holdout_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records = _setup()
    seen: list[Any] = []

    def fake(st: Any, version: str | None) -> dict[str, str | None]:
        seen.append(version)
        return {}

    monkeypatch.setattr(mh, "holdout_support", fake)
    _run(store, records)
    assert seen == ["0"]


def test_suspended_fires_stay_in_the_evidence() -> None:
    """Finding: a hidden (suspended) rating must keep feeding the evidence."""
    store, records = _setup()
    board = json.loads(store.blobs[next(n for n in store.blobs if n.endswith("board.json"))])
    fs.apply_to_preview(
        board["games"][0]["preview"],
        {
            "cells": {
                **{c: {"status": fs.RESEARCH} for c in fs.CELLS},
                "FG/spread": {"status": fs.SUSPENDED, "reason": fs.SUSPENDED_REASON},
            }
        },
    )
    assert board["games"][0]["preview"]["fire_ratings"]["spread"]["rating"] is None
    block = mh.fire_block(board, "g1", "FG", "spread")
    assert block["rating"] == 3 and block["served_rating"] is None and block["suspended"]
    name = next(n for n in store.blobs if n.endswith("board.json"))
    store.upload_blob(name, json.dumps(board).encode())
    report = _run(store, records)
    assert report["cells"]["FG/spread"]["fires"]["n"] == 4


def test_unresolved_attributions_are_retried_and_saved() -> None:
    store, records = _setup()
    name = next(n for n in store.blobs if n.endswith("board.json"))
    board = store.blobs.pop(name)
    store.blobs[name.replace("/run=", "/missing=")] = b""  # listing no longer finds it
    first = _run(store, records)
    assert first["boards_opened"] == 0
    assert first["cells"]["FG/spread"]["attributed"] == 0
    cache = json.loads(store.blobs[mh.EVIDENCE_BLOB.format(season=2026)])
    assert cache["g1|FG|spread"]["board_found"] is False
    assert cache["g1|FG|spread"]["attempts"] == 1
    store.blobs[name] = b"{not json"  # archived but malformed: still unresolved
    _run(store, records)
    cache = json.loads(store.blobs[mh.EVIDENCE_BLOB.format(season=2026)])
    assert cache["g1|FG|spread"]["attempts"] == 2  # replaced entry persisted (same length)
    store.blobs[name] = board
    third = _run(store, records)
    assert third["boards_opened"] == 1
    assert third["cells"]["FG/spread"]["fires"]["n"] == 4
    frozen = json.loads(store.blobs[mh.EVIDENCE_BLOB.format(season=2026)])
    assert frozen["g1|FG|spread"]["board_found"] is True
    assert _run(store, records)["boards_opened"] == 0  # found entries are never reopened


def test_attribution_retries_are_capped() -> None:
    cache = {"k": {"board_found": False, "attempts": mh.MAX_ATTRIBUTION_ATTEMPTS}}
    record = _record("g", published=NOW, kickoff=NOW)
    cache["g|FG|spread"] = dict(cache.pop("k"))
    calls: list[datetime] = []

    def board_for(ts: datetime) -> None:
        calls.append(ts)

    mh.attribute_fires([record], cache, board_for)
    assert calls == []


def test_legacy_grades_and_moved_lines_are_excluded_and_counted() -> None:
    kickoff = NOW - timedelta(days=1)
    records = [
        _record("a", published=kickoff - timedelta(days=1), kickoff=kickoff, grading_method=None),
        _record(
            "b",
            published=kickoff - timedelta(days=1),
            kickoff=kickoff,
            line=-3.0,
            closing_line=-4.5,
        ),
        _record(
            "c",
            published=kickoff - timedelta(days=1),
            kickoff=kickoff,
            line=-3.0,
            closing_line=-3.0,
        ),
    ]
    attributions = {
        f"{g}|FG|spread": {"board_found": True, "fire": {"rating": 2, "side": "home"}}
        for g in ("a", "b", "c")
    }
    report = mh.compute_health(
        season=2026, records=records, attributions=attributions, latest_board=None, now=NOW
    )
    fires = report["cells"]["FG/spread"]["fires"]
    assert fires["legacy_grades_excluded"] == 1
    assert fires["n_graded"] == 2  # b and c (selected_side_v2)
    assert fires["roi_excluded_line_moved"] == 1  # b: graded at -3.0, closed at -4.5
    assert fires["n_roi"] == 1  # c only


def test_ledger_failure_keeps_the_last_fire_status() -> None:
    store = FakeBlobStore()
    kept: dict[str, Any] = {
        "rule_id": fs.RULE_ID,
        "cells": {c: {"status": fs.RESEARCH} for c in fs.CELLS},
    }
    kept["cells"]["FG/spread"] = {"status": fs.SUSPENDED, "reason": fs.SUSPENDED_REASON}
    store.upload_blob(fs.STATUS_BLOB, json.dumps(kept).encode())

    def broken(season: int) -> list[BetRecord]:
        if season == 2025:
            raise OSError("blob timeout")
        return []

    report = mh.run_model_health(
        store, season=2026, now=NOW, read_records=broken, list_names=_list(store)
    )
    assert "LEDGER_UNAVAILABLE" in report["breaches"] and report["fire_status_published"] is False
    assert json.loads(store.blobs[mh.LATEST_BLOB])["status"] == "BREACH"  # report still written
    assert json.loads(store.blobs[fs.STATUS_BLOB]) == kept
    assert fs.load_statuses(store)["cells"]["FG/spread"]["status"] == fs.SUSPENDED


def test_missing_ledger_is_a_breach_not_an_empty_report() -> None:
    store = FakeBlobStore()

    def missing(season: int) -> list[BetRecord]:
        raise FileNotFoundError("tracking/bet_ledger.sqlite3")

    report = mh.run_model_health(
        store, season=2026, now=NOW, read_records=missing, list_names=_list(store)
    )
    assert report["ledger_error"] == "ledger not found"
    assert "LEDGER_UNAVAILABLE" in report["breaches"]


def test_attribution_totals_and_recent_gap_breach(caplog: pytest.LogCaptureFixture) -> None:
    store = FakeBlobStore()
    found_at = NOW - timedelta(days=1)
    kickoff = NOW + timedelta(days=3)
    _put_board(
        store,
        _board(found_at, [_game("a", kickoff, {"spread": _fire(3, "home_cover")})]),
        found_at,
    )
    store.upload_blob(
        mh.LATEST_BOARD_BLOB, json.dumps(_board(NOW - timedelta(hours=1), [])).encode()
    )
    records = [
        _record("a", published=found_at, kickoff=kickoff, clv=None, won=None),
        # archive missing, published 2 days ago: lost fire evidence -> breach
        _record("b", published=NOW - timedelta(days=2), kickoff=kickoff, clv=None, won=None),
        # inside the grace window (archive upload may still be pending): not a breach yet
        _record("c", published=NOW - timedelta(hours=1), kickoff=kickoff, clv=None, won=None),
        # older than the window: counted as unattributed, no longer alerted
        _record("d", published=NOW - timedelta(days=9), kickoff=kickoff, clv=None, won=None),
    ]
    with caplog.at_level(logging.INFO, logger="gbsv_nfl.tracking.model_health"):
        report = _run(store, records)
    att = report["attribution"]
    assert att["first_entries"] == 4 and att["attributed"] == 1 and att["fires"] == 1
    assert att["settled_fires_with_clv"] == 0
    assert att["unattributed_recent"] == 1 and att["unattributed_recent_examples"] == [
        "b|FG|spread"
    ]
    assert report["breaches"] == ["FIRE_ATTRIBUTION_GAP"] and report["status"] == "BREACH"
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith(mh.LOG_TAG))
    assert "attributed=1 fires=1 settled_fires=0 unattributed_recent=1" in line
    assert "FIRE_ATTRIBUTION_GAP" in line


def test_fully_attributed_run_has_no_gap() -> None:
    store = FakeBlobStore()
    found_at = NOW - timedelta(days=1)
    kickoff = NOW + timedelta(days=3)
    _put_board(
        store, _board(found_at, [_game("a", kickoff, {"spread": _fire(2, "home_cover")})]), found_at
    )
    store.upload_blob(
        mh.LATEST_BOARD_BLOB, json.dumps(_board(NOW - timedelta(hours=1), [])).encode()
    )
    report = _run(store, [_record("a", published=found_at, kickoff=kickoff, clv=None, won=None)])
    assert report["attribution"]["unattributed_recent"] == 0
    assert report["status"] == "OK"


def test_fire_recorded_on_the_entry_needs_no_board_archive() -> None:
    from dataclasses import replace

    store = FakeBlobStore()  # no board archive at all (deleted by the 7-day lifecycle rule)
    store.upload_blob(
        mh.LATEST_BOARD_BLOB, json.dumps(_board(NOW - timedelta(hours=1), [])).encode()
    )
    kickoff = NOW - timedelta(days=2)
    published = NOW - timedelta(days=10)
    fire = {"rating": 3, "side": "home", "edge_prob": 0.05}
    rec = replace(_record("a", published=published, kickoff=kickoff, clv=0.02), entry_fire=fire)
    unpriced = replace(
        _record("u", published=published, kickoff=kickoff), bookmaker="N/A", stake_policy="NO_BET"
    )
    report = _run(store, [rec, unpriced])
    att = report["attribution"]
    assert att["attributed"] == 1 and att["from_ledger_entry"] == 1 and att["fires"] == 1
    assert att["unpriced_first_entries"] == 1
    assert report["boards_opened"] == 0
    fires = report["cells"]["FG/spread"]["fires"]
    assert fires["n"] == 1 and fires["clv_probability"]["mean"] == 0.02
    cache = json.loads(store.blobs[mh.EVIDENCE_BLOB.format(season=2026)])
    assert cache["a|FG|spread"]["source"] == "ledger_entry"


def test_entry_republished_at_a_new_time_is_reattributed() -> None:
    from dataclasses import replace

    first_seen = NOW - timedelta(days=3)
    record = _record("a", published=first_seen, kickoff=NOW + timedelta(days=2))
    cache: dict[str, Any] = {
        "a|FG|spread": {
            "published_at_utc": first_seen.replace(microsecond=0).isoformat(),
            "board_found": False,
            "attempts": mh.MAX_ATTRIBUTION_ATTEMPTS,
        }
    }
    upgraded = replace(
        record,
        published_at_utc=NOW - timedelta(days=1),
        entry_fire={"rating": 2, "side": "home"},
    )
    mh.attribute_fires([upgraded], cache, lambda ts: None)
    assert cache["a|FG|spread"]["board_found"] is True
    assert cache["a|FG|spread"]["fire"]["rating"] == 2
    # An entry with no recorded fire (written before this change) still uses the archive.
    calls: list[datetime] = []
    mh.attribute_fires([replace(record, game_id="b")], cache, lambda ts: calls.append(ts))
    assert len(calls) == 1
