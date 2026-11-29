"""Evidence-driven fire status: the pre-registered decision, loading and board annotation."""

from __future__ import annotations

import json
from typing import Any

import pytest
from synthetic_refit_data import FakeBlobStore

from gbsv_nfl.tracking import fire_status as fs


def test_rule_json_is_the_committed_rule() -> None:
    assert fs.committed_rule_json() == json.loads(json.dumps(fs.FIRE_STATUS_RULE))
    assert fs.FIRE_STATUS_RULE["min_settled"] == 100
    assert fs.FIRE_STATUS_RULE["min_fire_rating"] == 2
    assert len(fs.CELLS) == 15


def _weeks(n: int, weeks: int = 20) -> list[tuple[int, int]]:
    return [(2026, 1 + i % weeks) for i in range(n)]


def test_todays_evidence_is_research_everywhere() -> None:
    """Few settled fires (as in today's ledger) can never validate or suspend a market."""
    for n in (0, 1, 30, 99):
        out = fs.decide([-0.02] * n, _weeks(n), holdout=fs.SUPPORTS)
        assert out["status"] == fs.RESEARCH
        assert out["reason"] == "fewer than min_settled settled fires"
    default = fs.default_statuses()
    assert {c["status"] for c in default["cells"].values()} == {fs.RESEARCH}
    assert set(default["cells"]) == set(fs.CELLS)


def test_validated_needs_live_ci_above_zero_and_holdout_support() -> None:
    clv = [0.01 + 0.001 * (i % 7) for i in range(150)]
    assert fs.decide(clv, _weeks(150), holdout=fs.SUPPORTS)["status"] == fs.VALIDATED
    out = fs.decide(clv, _weeks(150), holdout=None)
    assert out["status"] == fs.RESEARCH and "holdout" in str(out["reason"])
    assert fs.decide(clv, _weeks(150), holdout="NEUTRAL")["status"] == fs.RESEARCH


def test_suspended_when_live_ci_entirely_below_zero() -> None:
    clv = [-0.01 - 0.001 * (i % 5) for i in range(120)]
    out = fs.decide(clv, _weeks(120), holdout=fs.SUPPORTS)
    assert out["status"] == fs.SUSPENDED and out["reason"] == fs.SUSPENDED_REASON
    assert out["ci_high"] is not None and out["ci_high"] < 0


def test_ci_straddling_zero_stays_research() -> None:
    clv = [0.03 if i % 2 else -0.03 for i in range(200)]
    out = fs.decide(clv, _weeks(200), holdout=fs.SUPPORTS)
    assert out["status"] == fs.RESEARCH and out["reason"] == "live CLV CI includes 0"


def test_single_week_has_no_cluster_ci() -> None:
    out = fs.decide([0.05] * 150, [(2026, 3)] * 150, holdout=fs.SUPPORTS)
    assert out["status"] == fs.RESEARCH and out["ci_low"] is None


def test_validation_boundary_is_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs, "cluster_bootstrap_ci", lambda *a, **k: (0.0, 0.02))
    assert fs.decide([0.01] * 150, _weeks(150), holdout=fs.SUPPORTS)["status"] == fs.RESEARCH
    monkeypatch.setattr(fs, "cluster_bootstrap_ci", lambda *a, **k: (5e-324, 0.02))
    assert fs.decide([0.01] * 150, _weeks(150), holdout=fs.SUPPORTS)["status"] == fs.VALIDATED
    monkeypatch.setattr(fs, "cluster_bootstrap_ci", lambda *a, **k: (-0.02, 0.0))
    assert fs.decide([0.01] * 150, _weeks(150), holdout=fs.SUPPORTS)["status"] == fs.RESEARCH


def test_cluster_bootstrap_is_seeded_and_resamples_weeks() -> None:
    values = [0.1] * 10 + [-0.1] * 10
    clusters = [(2026, 1)] * 10 + [(2026, 2)] * 10
    a = fs.cluster_bootstrap_ci(values, clusters, samples=500, seed=1, confidence=0.95)
    b = fs.cluster_bootstrap_ci(values, clusters, samples=500, seed=1, confidence=0.95)
    assert a == b and a is not None
    assert a[0] == pytest.approx(-0.1) and a[1] == pytest.approx(0.1)  # whole weeks move
    with pytest.raises(ValueError):
        fs.cluster_bootstrap_ci([1.0], [], samples=10, seed=1, confidence=0.95)


def _status_body(status: str = fs.RESEARCH, **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "rule_id": fs.RULE_ID,
        "generated_at_utc": "2026-12-01T12:05:00+00:00",
        "cells": {c: {"status": fs.RESEARCH, "reason": "x"} for c in fs.CELLS},
    }
    body["cells"]["FG/spread"] = {"status": status, "reason": "r"}
    body.update(kw)
    return body


def test_load_statuses_validates_and_falls_back() -> None:
    assert fs.load_statuses(None)["source"] == "blob persistence not configured"
    store = FakeBlobStore()
    assert fs.load_statuses(store)["source"] == "NO_HEALTH_REPORT"
    store.upload_blob(fs.STATUS_BLOB, json.dumps(_status_body(fs.SUSPENDED)).encode())
    loaded = fs.load_statuses(store)
    assert loaded["cells"]["FG/spread"]["status"] == fs.SUSPENDED
    assert loaded["source"] == fs.STATUS_BLOB
    for bad in (
        b"not json",
        json.dumps(_status_body("FIRE_MAYBE")).encode(),
        json.dumps(_status_body(rule_id="other")).encode(),
        json.dumps({"rule_id": fs.RULE_ID, "cells": {"FG/spread": {}}}).encode(),
    ):
        store.upload_blob(fs.STATUS_BLOB, bad)
        assert {c["status"] for c in fs.load_statuses(store)["cells"].values()} == {fs.RESEARCH}
    store.fail_reads = OSError("down")
    assert "unreadable" in fs.load_statuses(store)["source"]


def _preview() -> dict[str, Any]:
    block = {"rating": 3, "side": "home_cover", "status": "RESEARCH_ONLY", "reason": "x"}
    return {
        "fire_ratings": {"spread": dict(block), "total": dict(block, rating=None)},
        "segments": {"1H": {"fire_ratings": {"spread": dict(block)}}, "bad": "x"},
    }


def test_research_status_only_labels_the_served_rating() -> None:
    preview = _preview()
    fs.apply_to_preview(preview, fs.default_statuses())
    spread = preview["fire_ratings"]["spread"]
    assert spread["rating"] == 3 and spread["fire_status"] == fs.RESEARCH
    assert "suspended_rating" not in spread
    assert preview["segments"]["1H"]["fire_ratings"]["spread"]["fire_status"] == fs.RESEARCH
    fs.apply_to_preview("nope", fs.default_statuses())  # type: ignore[arg-type]


def test_suspended_status_hides_the_rating_with_reason() -> None:
    preview = _preview()
    statuses = fs.default_statuses()
    statuses["cells"]["FG/spread"] = {"status": fs.SUSPENDED, "reason": fs.SUSPENDED_REASON}
    statuses["cells"]["1H/spread"] = {"status": fs.SUSPENDED, "reason": fs.SUSPENDED_REASON}
    fs.apply_to_preview(preview, statuses)
    spread = preview["fire_ratings"]["spread"]
    assert spread["rating"] is None and spread["suspended_rating"] == 3
    assert spread["reason"] == fs.SUSPENDED_REASON
    assert preview["segments"]["1H"]["fire_ratings"]["spread"]["rating"] is None
    block = fs.board_block(statuses)
    assert block["staking_effect"].startswith("none")
    assert block["cells"]["FG/spread"]["status"] == fs.SUSPENDED
