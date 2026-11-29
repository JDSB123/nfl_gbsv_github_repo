"""Monitoring wiring: fire status on the board and the card, the daily health timer, refit
market evidence and the log alerts (SYNTHETIC TEST-ONLY inputs, no Azure calls)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import synthetic_refit_data as syn
from test_model_refit_wiring import _board, _call_timer

from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.models import refit_job
from gbsv_nfl.tracking import fire_status as fs

ROOT = Path(__file__).resolve().parents[2]


def test_board_publishes_research_fire_status_without_changing_ratings(tmp_path: Path) -> None:
    board = _board(tmp_path)
    block = board["fire_status"]
    assert block["rule_id"] == fs.RULE_ID and set(block["cells"]) == set(fs.CELLS)
    assert {c["status"] for c in block["cells"].values()} == {fs.RESEARCH}
    preview = board["games"][0]["preview"]
    for market, rating in preview["fire_ratings"].items():
        assert rating["fire_status"] == fs.RESEARCH, market
        assert "suspended_rating" not in rating
    assert board["staking_policy"] == "PASS"


def test_board_hides_suspended_ratings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl.storage import blob_sync

    store = syn.FakeBlobStore()
    body: dict[str, Any] = {
        "rule_id": fs.RULE_ID,
        "cells": {c: {"status": fs.RESEARCH, "reason": None} for c in fs.CELLS},
    }
    body["cells"]["FG/spread"] = {"status": fs.SUSPENDED, "reason": fs.SUSPENDED_REASON}
    store.upload_blob(fs.STATUS_BLOB, json.dumps(body).encode())
    monkeypatch.setattr(blob_sync, "open_container", lambda: store)
    reg.RUNTIME.reset()
    board = _board(tmp_path)
    assert board["fire_status"]["cells"]["FG/spread"]["status"] == fs.SUSPENDED
    spread = board["games"][0]["preview"]["fire_ratings"]["spread"]
    assert spread["fire_status"] == fs.SUSPENDED and spread["rating"] is None
    assert board["staking_policy"] == "PASS"
    reg.RUNTIME.reset()


def test_board_survives_an_unopenable_store(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl.pipeline import board
    from gbsv_nfl.storage import blob_sync

    def boom() -> None:
        raise RuntimeError("no credential")

    monkeypatch.setattr(blob_sync, "open_container", boom)
    statuses = board._load_fire_statuses()
    assert statuses["source"].startswith("blob unavailable")


def test_card_carries_the_board_fire_status() -> None:
    from gbsv_nfl.evaluation.picks import _card_fire_status

    default = _card_fire_status({})
    assert default["source"] == "board has no fire_status"
    assert {c["status"] for c in default["cells"].values()} == {fs.RESEARCH}
    block = fs.board_block(fs.default_statuses("models/health/fire_status.json"))
    assert _card_fire_status({"fire_status": block}) is block


def test_model_health_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa
    from gbsv_nfl.tracking import model_health

    monkeypatch.setattr(fa, "open_container", lambda: None)
    _call_timer(fa.model_health_timer)  # skipped, no error
    names = ["predictions/model=v/run=20261201T000000Z/board.json", "x/other.json"]
    client = SimpleNamespace(list_blob_names=lambda name_starts_with: names)
    container = SimpleNamespace(container_client=client)
    monkeypatch.setattr(fa, "open_container", lambda: container)
    seen: dict[str, Any] = {}

    from gbsv_nfl.tracking.ledger import BetRecordStore

    reads: list[int | None] = []
    rows = [SimpleNamespace(season=2025), SimpleNamespace(season=2026)]

    def fake_read(self: Any, season: int | None = None) -> Any:
        reads.append(season)
        return tuple(rows), "test"

    monkeypatch.setattr(BetRecordStore, "read_records_strict", fake_read)

    def fake_run(store: Any, **kw: Any) -> dict[str, Any]:
        seen["store"] = store
        seen["names"] = kw["list_names"]("predictions/")
        seen["2025"] = kw["read_records"](2025)
        seen["2026"] = kw["read_records"](2026)
        return {}

    monkeypatch.setattr(model_health, "run_model_health", fake_run)
    _call_timer(fa.model_health_timer)
    assert seen["store"] is container and seen["names"] == names[:1]
    assert reads == [None]  # one ledger download for both seasons
    assert seen["2025"] == rows[:1] and seen["2026"] == rows[1:]

    def boom(store: Any, **kw: Any) -> Any:
        raise RuntimeError("ledger")

    monkeypatch.setattr(model_health, "run_model_health", boom)
    with pytest.raises(RuntimeError):
        _call_timer(fa.model_health_timer)


def test_refit_evaluation_carries_market_evidence_for_the_active_set() -> None:
    base = reg.baseline_set()
    _, evaluation = refit_job.build_candidate(
        syn.build(),
        base,
        reg.sha256_hex(reg.canonical_bytes(base)),
        now=datetime(2026, 12, 1, tzinfo=UTC),
        protocol=syn.TEST_PROTOCOL,
    )
    evidence = evaluation["market_evidence"]
    assert evidence["rule"]["id"] == refit_job.MARKET_EVIDENCE_RULE["id"]
    for who in ("active", "candidate"):
        assert set(evidence[who]) == {"FG/spread", "FG/total", "FG/moneyline"}
        for cell in evidence[who].values():
            assert cell["verdict"] in {"SUPPORTS", "CONTRADICTS", "NEUTRAL", "INSUFFICIENT"}
    assert evidence["active"]["FG/spread"]["n"] > 0


def test_market_evidence_verdicts() -> None:
    assert refit_job._verdict(None, 500) == "INSUFFICIENT"
    assert refit_job._verdict({"mean": -0.1, "se": 0.01}, 199) == "INSUFFICIENT"
    assert refit_job._verdict({"mean": -0.1, "se": 0.01}, 500) == "SUPPORTS"
    assert refit_job._verdict({"mean": 0.1, "se": 0.01}, 500) == "CONTRADICTS"
    assert refit_job._verdict({"mean": 0.001, "se": 0.01}, 500) == "NEUTRAL"
    import pandas as pd

    frame = pd.DataFrame({"season": [2025], "week": [1], "spread_line": [3.0], "result": [7.0]})
    out = refit_job._side_market_evidence(
        frame,
        frame["spread_line"].to_numpy(),
        line="spread_line",
        actual="result",
        price_a="home_spread_odds",
        price_b="away_spread_odds",
        cal=reg.baseline_set().groups.fg_calibration.cal_cover,
    )
    assert out["verdict"] == "INSUFFICIENT" and out["n"] == 0
