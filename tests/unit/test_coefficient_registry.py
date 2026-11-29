"""Coefficient registry: baseline == today's constants, schema validation, install/fallback/TTL."""

from __future__ import annotations

import copy
import importlib
import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError
from synthetic_refit_data import FakeBlobStore

from gbsv_nfl.models import coefficient_registry as reg

PINNED_BASELINE_SHA256 = "9513e031be85c865aa47741655224ba6dc391fe465ee4558e0d4506e4799a50b"


def _same(a: Any, b: Any) -> bool:
    """Deep equality that also requires identical container and number types."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return bool(a.keys() == b.keys()) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, frozenset):
        return bool(a == b)
    return bool(a == b)


@pytest.fixture
def restore() -> Iterator[None]:
    yield
    reg.restore_baseline()
    reg.RUNTIME.reset()


def test_baseline_equals_every_served_constant_exactly() -> None:
    values = reg.runtime_values(reg.baseline_set().groups)
    assert len(values) == len(reg._PRIMARY)
    for (module, attr), value in values.items():
        live = getattr(importlib.import_module(module), attr)
        assert _same(live, value), f"{module}.{attr}"


def test_baseline_pins_the_owner_override_values() -> None:
    from gbsv_nfl.models import stats_joint_coefs as c
    from gbsv_nfl.pipeline import board_preview_segments as seg

    g = reg.baseline_set().groups
    assert g.fg_calibration.cal_cover.a == 0.31386 == c.CAL_COVER["a"]
    assert g.fg_calibration.cal_over.a == 0.03268 == c.CAL_OVER["a"]
    assert g.fg_calibration.cal_moneyline_market.a == 1.0 == c.CAL_MONEYLINE_MARKET["a"]
    assert g.fg_calibration.cal_method == "platt_walk_forward_2018_2022"
    assert g.fg_calibration.cal_moneyline_method == c.CAL_MONEYLINE_METHOD
    assert g.segment_calibration.entries["fg/team_total"] == (0.1062, -0.0262)
    assert g.segment_calibration.fire_thresholds["fg/team_total"] == (0.035, 0.0231, 0.0124, 0.0082)
    assert g.segment_calibration.shrunk_entries == []
    assert frozenset() == seg.SHRUNK_CALIBRATION
    # The shrink rule's output (slope 0) is recorded as the override's rule_output.
    outputs = {o.path: o.rule_output for o in reg.baseline_set().owner_overrides}
    assert outputs["fg_calibration.cal_cover.a"] == c.CAL_COVER_SHRUNK["a"] == 0.0
    assert outputs["fg_calibration.cal_moneyline_method"] == c.CAL_MONEYLINE_METHOD_SHRUNK


def test_committed_baseline_json_is_the_snapshot() -> None:
    data = reg.canonical_bytes(reg.baseline_set())
    assert reg.BASELINE_JSON.read_bytes() == data
    assert reg.sha256_hex(data) == PINNED_BASELINE_SHA256
    assert reg.committed_baseline_json()["version"] == "0"
    assert reg.parse_set(data) == reg.baseline_set()


def test_live_groups_reads_back_the_baseline() -> None:
    assert reg.live_groups() == reg.baseline_set().groups


def _dump() -> dict[str, Any]:
    return reg.baseline_set().model_dump(mode="json")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("groups", "fg_calibration", "cal_cover", "a"), -0.1),
        (("groups", "fg_calibration", "cal_cover", "sd"), 0.0),
        (("groups", "joint", "stack", "extra"), 1.0),
        (("groups", "joint", "enet_coefs", "Bad-Name"), 1.0),
        (("groups", "segment_params", "params", "fg"), [0.9, 1.0, 9.0, 9.0, 0.0]),
        (("groups", "segment_params", "params", "1h"), [0.5, 0.5, 6.0, 6.0, 1.5]),
        (
            ("groups", "segment_calibration", "fire_thresholds", "1h/spread"),
            [0.01, 0.02, 0.03, 0.04],
        ),
        (("groups", "segment_outcome_calibration", "entries", "fg/moneyline"), 1.0),
        (("groups", "segment_scores", "vars"), ["q1_for"]),
        (("version",), "has space"),
        (("kind",), "refit_candidate"),
        (("created_at_utc",), "2026-11-29T00:00:00"),
    ],
)
def test_schema_rejects_invalid_sets(path: tuple[str, ...], value: Any) -> None:
    body = _dump()
    node = body
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValidationError):
        reg.CoefficientSet.model_validate(body)


def test_schema_rejects_nan_and_unknown_fields() -> None:
    body = _dump()
    body["groups"]["joint"]["enet_intercept"] = float("nan")
    with pytest.raises(ValidationError):
        reg.CoefficientSet.model_validate(body)
    body = _dump()
    body["surprise"] = 1
    with pytest.raises(ValidationError):
        reg.CoefficientSet.model_validate(body)


def test_owner_override_must_match_served_value() -> None:
    body = _dump()
    body["groups"]["fg_calibration"]["cal_cover"]["a"] = 0.0
    with pytest.raises(ValidationError, match="owner override"):
        reg.CoefficientSet.model_validate(body)


def test_paths() -> None:
    tree = {"a": {"b/c": [1, 2]}}
    assert reg.get_path(tree, "a.b/c") == [1, 2]
    reg.set_path(tree, "a.b/c", [3])
    assert tree["a"]["b/c"] == [3]
    with pytest.raises(KeyError):
        reg.get_path(tree, "a.zz")
    with pytest.raises(KeyError):
        reg.set_path(tree, "a.zz", 1)


def _modified_set(version: str = "refit-test-1", slope: float = 0.5) -> reg.CoefficientSet:
    body = _dump()
    body.update(version=version, kind="refit_candidate", parent_version="0", owner_overrides=[])
    body["groups"]["fg_calibration"]["cal_cover"]["a"] = slope
    body["groups"]["fg_calibration"]["cal_cover"]["sd"] = 12.0
    body["groups"]["joint"]["stack"]["v4"] = 0.7
    body["groups"]["joint"]["enet_coefs"].pop("inj_d")
    body["groups"]["segment_scores"]["halflife_games"] = 4
    body["groups"]["segment_params"]["params"]["1h"][0] = 0.51
    body["groups"]["segment_calibration"]["entries"]["1h/total"] = [0.5, 0.0]
    body["groups"]["segment_outcome_calibration"]["entries"]["1q/moneyline"] = 0.7
    return reg.CoefficientSet.model_validate(body)


@pytest.mark.usefixtures("restore")
def test_install_rebinds_primary_aliases_and_derived_then_restores() -> None:
    from gbsv_nfl.models import (
        segment_scores,
        stats_ensemble,
        stats_joint,
        stats_joint_coefs,
        stats_residual,
    )
    from gbsv_nfl.pipeline import board_preview, board_preview_segments, board_pricing

    base_bounds = copy.deepcopy(stats_residual.ABSENCE_UPPER_BOUNDS)
    cs = _modified_set()
    reg.install(cs.groups)
    assert stats_joint_coefs.CAL_COVER == {"a": 0.5, "b": 0.0, "sd": 12.0}
    assert board_pricing.FG_SIGMA_MARGIN == 12.0 == vars(board_preview)["FG_SIGMA_MARGIN"]
    assert vars(stats_joint)["STACK"]["v4"] == 0.7
    assert "inj_d" not in vars(stats_joint)["ENET_COEFS"]
    assert vars(stats_ensemble)["JOINT_TOTAL_SD"] == stats_joint_coefs.JOINT_TOTAL_SD
    assert segment_scores.HALFLIFE == 4.0 and vars(segment_scores)["COEFS"]["halflife_games"] == 4
    assert board_preview_segments.SEGMENT_PARAMS["1h"][0] == 0.51
    assert board_preview_segments.SEGMENT_CALIBRATION[("1h", "total")] == (0.5, 0.0)
    assert board_preview_segments.SEGMENT_OUTCOME_CALIBRATION[("1q", "moneyline")] == 0.7
    assert (
        pytest.approx(-(0.7 * stats_ensemble.STACK_MARGIN_AVAIL["injury"]))
        == stats_residual.BASE_INJURY_POINTS_PER_UNIT
    )
    assert base_bounds != stats_residual.ABSENCE_UPPER_BOUNDS
    assert reg.live_groups() == cs.groups
    reg.restore_baseline()
    test_baseline_equals_every_served_constant_exactly()
    assert base_bounds == stats_residual.ABSENCE_UPPER_BOUNDS
    assert board_pricing.FG_SIGMA_MARGIN == 11.75


@pytest.mark.usefixtures("restore")
def test_no_module_keeps_a_stale_alias_after_install() -> None:
    """Any gbsv_nfl module binding a served constant by name must be rebound by install."""
    baseline = reg._BASELINE_RUNTIME
    reg.install(_modified_set().groups)
    stale = []
    for name, module in list(sys.modules.items()):
        if not name.startswith("gbsv_nfl.") or name == "gbsv_nfl.models.coefficient_registry":
            continue
        for (_owner, attr), base_value in baseline.items():
            value = getattr(module, attr, None)
            if value is not None and value is not base_value and _same(value, base_value):
                live = getattr(importlib.import_module(_owner), attr)
                if not _same(live, base_value):
                    stale.append(f"{name}.{attr}")
    assert stale == []


def _publish(store: FakeBlobStore, cs: reg.CoefficientSet, *, sha: str | None = None) -> str:
    data = reg.canonical_bytes(cs)
    store.upload_blob(reg.coefficients_blob(cs.version), data)
    pointer = reg.ActivePointer(
        schema_version=reg.POINTER_SCHEMA_VERSION,
        version=cs.version,
        sha256=sha or reg.sha256_hex(data),
        promoted_at_utc=datetime(2026, 12, 1, tzinfo=UTC),
        previous_version="0",
        action="promote",
        actor="test",
    )
    store.upload_blob(reg.ACTIVE_POINTER_BLOB, reg.canonical_bytes(pointer))
    return reg.sha256_hex(data)


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _runtime() -> tuple[reg.CoefficientRuntime, _Clock]:
    clock = _Clock()
    return reg.CoefficientRuntime(monotonic=clock), clock


@pytest.mark.usefixtures("restore")
def test_runtime_without_store_or_pointer_serves_baseline_without_installing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gbsv_nfl.models import stats_joint_coefs

    monkeypatch.setitem(stats_joint_coefs.CAL_COVER, "a", 0.0)  # a test's own override
    rt, _ = _runtime()
    status = rt.ensure_active(None)
    assert (status.version, status.source) == ("0", reg.SOURCE_BASELINE)
    assert status.fallback_reason == "blob persistence not configured"
    assert stats_joint_coefs.CAL_COVER["a"] == 0.0  # untouched: nothing installed
    rt2, _ = _runtime()
    assert rt2.ensure_active(FakeBlobStore()).fallback_reason == "no active pointer"
    assert stats_joint_coefs.CAL_COVER["a"] == 0.0


@pytest.mark.usefixtures("restore")
def test_runtime_installs_active_set_and_caches_for_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl.models import stats_joint_coefs

    monkeypatch.setenv(reg.TTL_ENV, "60")
    store = FakeBlobStore()
    sha = _publish(store, _modified_set())
    rt, clock = _runtime()
    status = rt.ensure_active(store)
    assert (status.version, status.source, status.sha256) == ("refit-test-1", "registry", sha)
    assert status.as_payload()["coefficient_version"] == "refit-test-1"
    assert stats_joint_coefs.CAL_COVER["a"] == 0.5
    reads = len(store.reads)
    clock.t = 59.0
    assert rt.ensure_active(store) == status
    assert len(store.reads) == reads  # cached within the TTL
    clock.t = 61.0
    again = rt.ensure_active(store)
    assert again.version == "refit-test-1" and len(store.reads) == reads + 1  # pointer only


@pytest.mark.usefixtures("restore")
@pytest.mark.parametrize("problem", ["sha", "missing", "invalid_json", "bad_pointer", "version"])
def test_runtime_invalid_registry_falls_back_to_baseline(problem: str) -> None:
    from gbsv_nfl.models import stats_joint_coefs

    store = FakeBlobStore()
    cs = _modified_set()
    _publish(store, cs, sha="0" * 64 if problem == "sha" else None)
    if problem == "missing":
        del store.blobs[reg.coefficients_blob(cs.version)]
    if problem == "invalid_json":
        bad = b'{"schema_version": "gbsv-nfl-coefficients-v1"}'
        store.blobs[reg.coefficients_blob(cs.version)] = bad
        pointer = json.loads(store.blobs[reg.ACTIVE_POINTER_BLOB])
        pointer["sha256"] = reg.sha256_hex(bad)
        store.blobs[reg.ACTIVE_POINTER_BLOB] = json.dumps(pointer).encode()
    if problem == "bad_pointer":
        store.blobs[reg.ACTIVE_POINTER_BLOB] = b'{"version": 1}'
    if problem == "version":
        other = _modified_set(version="refit-test-2")
        data = reg.canonical_bytes(other)
        store.blobs[reg.coefficients_blob(cs.version)] = data
        pointer = json.loads(store.blobs[reg.ACTIVE_POINTER_BLOB])
        pointer["sha256"] = reg.sha256_hex(data)
        store.blobs[reg.ACTIVE_POINTER_BLOB] = json.dumps(pointer).encode()
    rt, _ = _runtime()
    status = rt.ensure_active(store)
    assert (status.version, status.source) == ("0", reg.SOURCE_BASELINE)
    assert status.fallback_reason
    assert stats_joint_coefs.CAL_COVER["a"] == 0.31386


@pytest.mark.usefixtures("restore")
def test_runtime_keeps_last_good_on_read_errors_then_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gbsv_nfl.models import stats_joint_coefs

    monkeypatch.setenv(reg.TTL_ENV, "0")
    monkeypatch.setenv(reg.LAST_GOOD_ENV, "100")
    store = FakeBlobStore()
    _publish(store, _modified_set())
    rt, clock = _runtime()
    assert rt.ensure_active(store).source == reg.SOURCE_REGISTRY
    store.fail_reads = TimeoutError("blob down")
    clock.t = 50.0
    status = rt.ensure_active(store)
    assert (status.version, status.source) == ("refit-test-1", reg.SOURCE_LAST_GOOD)
    assert "TimeoutError" in str(status.fallback_reason)
    assert stats_joint_coefs.CAL_COVER["a"] == 0.5
    clock.t = 200.0
    status = rt.ensure_active(store)
    assert (status.version, status.source) == ("0", reg.SOURCE_BASELINE)
    assert stats_joint_coefs.CAL_COVER["a"] == 0.31386
    store.fail_reads = None
    clock.t = 201.0
    assert rt.ensure_active(store).version == "refit-test-1"


@pytest.mark.usefixtures("restore")
def test_runtime_pointer_to_version_zero_and_removed_pointer_restore_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gbsv_nfl.models import stats_joint_coefs

    monkeypatch.setenv(reg.TTL_ENV, "0")
    store = FakeBlobStore()
    _publish(store, _modified_set())
    rt, clock = _runtime()
    rt.ensure_active(store)
    pointer = json.loads(store.blobs[reg.ACTIVE_POINTER_BLOB])
    pointer["version"] = "0"
    store.blobs[reg.ACTIVE_POINTER_BLOB] = json.dumps(pointer).encode()
    clock.t = 1.0
    status = rt.ensure_active(store)
    assert (status.version, status.source) == ("0", reg.SOURCE_REGISTRY)
    assert stats_joint_coefs.CAL_COVER["a"] == 0.31386
    _publish(store, _modified_set())
    clock.t = 2.0
    assert rt.ensure_active(store).version == "refit-test-1"
    del store.blobs[reg.ACTIVE_POINTER_BLOB]
    clock.t = 3.0
    assert rt.ensure_active(store).fallback_reason == "no active pointer"
    assert stats_joint_coefs.CAL_COVER["a"] == 0.31386


@pytest.mark.usefixtures("restore")
def test_registry_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reg.ENABLED_ENV, "off")
    store = FakeBlobStore()
    _publish(store, _modified_set())
    rt, _ = _runtime()
    status = rt.ensure_active(store)
    assert status.source == reg.SOURCE_BASELINE and "disabled" in str(status.fallback_reason)
    assert store.reads == []


@pytest.mark.usefixtures("restore")
def test_ensure_active_coefficients_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import gbsv_nfl.storage.blob_sync as blob_sync

    def boom() -> None:
        raise RuntimeError("no credential")

    monkeypatch.setattr(blob_sync, "open_container", boom)
    status = reg.ensure_active_coefficients(force=True)
    assert status.source == reg.SOURCE_BASELINE
    assert "RuntimeError" in str(status.fallback_reason)
    monkeypatch.setattr(reg.RUNTIME, "ensure_active", boom)
    assert reg.ensure_active_coefficients(store=None).version == "0"
    assert reg.current_status().version == "0"
