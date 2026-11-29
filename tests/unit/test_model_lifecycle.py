"""Promotion gate (pre-registered rule), promote and rollback atomicity."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

import pytest
from synthetic_refit_data import FakeBlobStore

from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.models import model_lifecycle as life
from gbsv_nfl.models.model_fixes_round2 import mean_se_raw

NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)


def test_rule_json_is_the_committed_rule() -> None:
    assert life.committed_rule_json() == json.loads(json.dumps(life.PROMOTION_RULE))
    assert life.PROMOTION_RULE["z_crit"] == 1.959963984540054
    assert life.PROMOTION_RULE["auto_promote"]["default"] is False
    assert set(life.METRICS) == set(life.PROMOTION_RULE["metrics"])


def test_auto_promote_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(life.AUTO_PROMOTE_ENV, raising=False)
    assert life.auto_promote_enabled() is False
    monkeypatch.setenv(life.AUTO_PROMOTE_ENV, "TRUE")
    assert life.auto_promote_enabled() is True
    monkeypatch.setenv(life.AUTO_PROMOTE_ENV, "1")
    assert life.auto_promote_enabled() is False


def test_metric_decision_full_precision_boundaries() -> None:
    se = 0.0123456789
    edge = life.Z_CRIT * se
    assert life.metric_decision({"n": 500, "mean": edge, "se": se}, 200) == life.PASS
    above = math.nextafter(edge, math.inf)
    assert life.metric_decision({"n": 500, "mean": above, "se": se}, 200) == life.FAIL
    # Rounding the mean to 5 digits would hide this failure; the rule never rounds.
    tiny = {"n": 500, "mean": 2.0000004e-6, "se": 1e-6}
    assert round(tiny["mean"], 5) <= round(life.Z_CRIT * tiny["se"], 5) + 1e-5
    assert life.metric_decision(tiny, 200) == life.FAIL
    assert life.metric_decision({"n": 500, "mean": 0.0, "se": 0.0}, 200) == life.PASS
    assert life.metric_decision({"n": 500, "mean": 1e-12, "se": 0.0}, 200) == life.FAIL
    assert life.metric_decision({"n": 500, "mean": -5.0, "se": 0.0}, 200) == life.PASS
    assert life.metric_decision({"n": 199, "mean": -5.0, "se": 0.1}, 200) == life.INSUFFICIENT
    assert life.metric_decision({"n": 500, "mean": math.nan, "se": 0.1}, 200) == life.INVALID
    assert life.metric_decision({"n": 500, "mean": 0.1, "se": math.inf}, 200) == life.PASS


def test_metric_decision_on_paired_stats() -> None:
    diff = [0.01, -0.02, 0.03, -0.025] * 60
    clusters = [(2025, i % 17) for i in range(len(diff))]
    stats = mean_se_raw(diff, clusters)
    assert life.metric_decision(stats, 200) == life.PASS
    worse = mean_se_raw([d + 0.05 for d in diff], clusters)
    assert life.metric_decision(worse, 200) == life.FAIL


def _all_pass() -> dict[str, Any]:
    return {name: {"diff": {"n": 400, "mean": -0.01, "se": 0.01}} for name in life.METRICS}


def test_gate_requires_every_metric_change_and_consistency() -> None:
    out = life.gate(_all_pass(), changed_groups=["joint"], consistency_ok=True)
    assert out["promotable"] is True and out["reasons"] == []
    assert out["group_decisions"]["segment_calibration"] == "NOT_SCORED_CARRIED_FORWARD"
    metrics = _all_pass()
    metrics["fg_margin_abs_error"]["diff"]["mean"] = 0.5
    out = life.gate(metrics, changed_groups=["joint"], consistency_ok=True)
    assert out["promotable"] is False
    assert out["group_decisions"]["joint"] == life.FAIL
    metrics = _all_pass()
    del metrics["seg_1q_moneyline_log_loss"]
    out = life.gate(metrics, changed_groups=["joint"], consistency_ok=True)
    assert "seg_1q_moneyline_log_loss: INSUFFICIENT_ROWS" in out["reasons"]
    assert not life.gate(_all_pass(), changed_groups=[], consistency_ok=True)["promotable"]
    assert not life.gate(_all_pass(), changed_groups=["joint"], consistency_ok=False)["promotable"]


def _candidate(version: str = "refit-2026w12-a", slope_v4: float = 0.75) -> reg.CoefficientSet:
    body = reg.baseline_set().model_dump(mode="json")
    body.update(version=version, kind="refit_candidate", parent_version="0")
    body["groups"]["joint"]["stack"]["v4"] = slope_v4
    return reg.CoefficientSet.model_validate(body)


def _register(
    store: FakeBlobStore,
    cs: reg.CoefficientSet,
    *,
    promotable: bool = True,
    active_version: str = "0",
    sha: str | None = None,
) -> None:
    data = reg.canonical_bytes(cs)
    store.upload_blob(reg.coefficients_blob(cs.version), data)
    evaluation = {
        "candidate_version": cs.version,
        "candidate_sha256": sha or reg.sha256_hex(data),
        "active_version": active_version,
        "gate": {"rule_id": life.RULE_ID, "promotable": promotable, "reasons": []},
    }
    store.upload_blob(reg.evaluation_blob(cs.version), json.dumps(evaluation).encode())


def test_promote_then_rollback_roundtrip_and_history() -> None:
    store = FakeBlobStore()
    cand = _candidate()
    _register(store, cand)
    pointer = life.promote(store, cand.version, actor="owner", reason="gate passed", now=NOW)
    assert pointer.version == cand.version and pointer.previous_version == "0"
    assert pointer.evidence_path == reg.evaluation_blob(cand.version)
    assert reg.coefficients_blob("0") in store.blobs  # baseline registered for rollback
    active, sha = life.active_set(store)
    assert active.version == cand.version and sha == pointer.sha256
    rt = reg.CoefficientRuntime()
    try:
        assert rt.ensure_active(store).version == cand.version
    finally:
        rt.reset()
    back = life.rollback(store, actor="owner", now=NOW.replace(hour=13))
    assert (back.version, back.previous_version, back.action) == ("0", cand.version, "rollback")
    history = life.history_names(store)
    assert len(history) == 2 and history[0].endswith(f"_promote_{cand.version}.json")
    again = life.rollback(store, actor="owner", now=NOW.replace(hour=14))
    assert again.version == cand.version  # previously active, so allowed
    status = life.registry_status(store)
    assert status["active_version"] == cand.version and status["auto_promote"] is False


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("no_eval", "no evaluation.json"),
        ("gate_failed", "did not pass gate"),
        ("stale_active", "was evaluated against"),
        ("sha_mismatch", "different coefficients"),
        ("missing", "no coefficients.json"),
    ],
)
def test_promote_refusals_leave_the_pointer_unchanged(setup: str, message: str) -> None:
    store = FakeBlobStore()
    cand = _candidate()
    if setup != "missing":
        _register(
            store,
            cand,
            promotable=setup != "gate_failed",
            active_version="refit-older" if setup == "stale_active" else "0",
            sha="f" * 64 if setup == "sha_mismatch" else None,
        )
    if setup == "no_eval":
        del store.blobs[reg.evaluation_blob(cand.version)]
    with pytest.raises(life.PromotionError, match=message):
        life.promote(store, cand.version, actor="owner", now=NOW)
    assert reg.ACTIVE_POINTER_BLOB not in store.blobs


def test_promote_refuses_baseline_and_already_active() -> None:
    store = FakeBlobStore()
    with pytest.raises(life.PromotionError, match="baseline"):
        life.promote(store, "0", actor="owner")
    cand = _candidate()
    _register(store, cand)
    life.promote(store, cand.version, actor="owner", now=NOW)
    with pytest.raises(life.PromotionError, match="already active"):
        life.promote(store, cand.version, actor="owner", now=NOW)


def test_concurrent_pointer_change_aborts_without_partial_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeBlobStore()
    first, second = _candidate("refit-a"), _candidate("refit-b", 0.7)
    _register(store, first)
    life.promote(store, first.version, actor="owner", now=NOW)
    _register(store, second, active_version=first.version)
    before = dict(store.blobs)
    real = life.read_active

    def stale_read(s: Any) -> Any:
        pointer, etag = real(s)
        # Another writer swaps the pointer after this promote read it.
        store.upload_blob(reg.ACTIVE_POINTER_BLOB, store.blobs[reg.ACTIVE_POINTER_BLOB])
        return pointer, etag

    monkeypatch.setattr(life, "read_active", stale_read)
    with pytest.raises(life.PromotionError, match="changed concurrently"):
        life.promote(store, second.version, actor="owner", now=NOW)
    assert store.blobs[reg.ACTIVE_POINTER_BLOB] == before[reg.ACTIVE_POINTER_BLOB]
    assert life.history_names(store) == [n for n in sorted(before) if "/history/" in n]


def test_rollback_refusals() -> None:
    store = FakeBlobStore()
    with pytest.raises(life.PromotionError, match="nothing to roll back"):
        life.rollback(store, actor="owner")
    with pytest.raises(life.PromotionError, match="already active"):
        life.rollback(store, actor="owner", to_version="0")
    with pytest.raises(life.PromotionError, match="only the baseline"):
        life.rollback(store, actor="owner", to_version="refit-x")
    cand = _candidate()
    _register(store, cand)
    life.promote(store, cand.version, actor="owner", now=NOW)
    other = _candidate("refit-never-active", 0.6)
    _register(store, other)
    with pytest.raises(life.PromotionError, match="never active"):
        life.rollback(store, actor="owner", to_version=other.version)
    assert life.rollback(store, actor="owner", to_version="0", now=NOW).version == "0"


def test_registry_versions_are_immutable() -> None:
    store = FakeBlobStore()
    assert life.write_immutable(store, "models/registry/x/coefficients.json", b"a") is True
    assert life.write_immutable(store, "models/registry/x/coefficients.json", b"a") is False
    with pytest.raises(life.PromotionError, match="immutable"):
        life.write_immutable(store, "models/registry/x/coefficients.json", b"b")


def test_history_names_uses_prefix_listing_when_available() -> None:
    class Client:
        def list_blob_names(self, name_starts_with: str) -> list[str]:
            return [f"{name_starts_with}b.json", f"{name_starts_with}a.json"]

    class Store:
        container_client = Client()

    assert life.history_names(Store()) == [
        f"{reg.HISTORY_PREFIX}/a.json",
        f"{reg.HISTORY_PREFIX}/b.json",
    ]
    assert life.history_names(object()) == []
