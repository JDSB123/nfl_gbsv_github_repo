"""Versioned coefficient registry for the served stats model (Stack A, ``stats_ensemble_v5_joint``).

Every constant group the board serves from code is one group of a schema-validated JSON
coefficient set:

* ``joint``: ``stats_joint_coefs`` UNIT_*, JOINT_TOTAL_SD, ENET_*, STACK, TOTAL_V3 and
  ``stats_ensemble.STACK_MARGIN_AVAIL`` (v4);
* ``fg_calibration``: ``stats_joint_coefs`` CAL_COVER, CAL_OVER, CAL_METHOD,
  CAL_MONEYLINE_MARKET, CAL_MONEYLINE_METHOD;
* ``qb_adjust``: ``stats_qb_adjust`` QB-value hyperparameters and both stacks;
* ``segment_scores``: ``segment_score_coefs.COEFS`` (1H/1Q ridge);
* ``segment_params``: ``board_preview_segments.SEGMENT_PARAMS``;
* ``segment_calibration``: ``board_preview_segments`` SEGMENT_CALIBRATION (+ method),
  SHRUNK_CALIBRATION, MC_TO_ANALYTIC_BETA, SEGMENT_FIRE_THRESHOLDS;
* ``segment_outcome_calibration``: ``board_preview_segments.SEGMENT_OUTCOME_CALIBRATION``
  (+ method).

The in-code constants are version ``"0"`` (the baseline). They are snapshotted when this
module is imported, before anything can install a registry set, and
``registry_data/baseline_coefficients.json`` is that snapshot (a test pins the two equal).

Blob layout (container ``GBSV_NFL_BLOB_CONTAINER``)::

    models/registry/<version>/coefficients.json   immutable (written once, If-None-Match)
    models/registry/<version>/evaluation.json     immutable; refit candidates only
    models/registry/active.json                   pointer: version, sha256, promoted_at_utc,
                                                  previous_version, evidence_path, actor
    models/registry/candidates/latest.json        newest refit candidate (never served)
    models/registry/history/<ts>_<action>_<v>.json  one record per pointer change

Runtime (:func:`ensure_active_coefficients`): the active pointer is read at most once per TTL
(default 300 s). A valid pointer whose coefficients file matches its sha256 and validates is
installed by rebinding the module attributes above (and their known aliases and derived
constants). Anything else falls back:

* no blob store, registry disabled, no pointer, an invalid pointer or coefficients file, or a
  sha mismatch -> the in-code baseline (version ``"0"``, source ``in_code_baseline``);
* a read error (transient) after a registry set was installed -> keep that last good set for
  up to ``GBSV_NFL_COEFFICIENT_LAST_GOOD_MAX_AGE_SECONDS`` (default 6 h), source
  ``registry_last_good``; then the baseline.

``coefficient_version`` / ``coefficient_source`` are published on every board payload. Nothing
is installed when no registry set loads, so tests that monkeypatch the constants are untouched.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

SCHEMA_VERSION: Literal["gbsv-nfl-coefficients-v1"] = "gbsv-nfl-coefficients-v1"
POINTER_SCHEMA_VERSION: Literal["gbsv-nfl-coefficient-pointer-v1"] = (
    "gbsv-nfl-coefficient-pointer-v1"
)
BASELINE_VERSION = "0"
BASELINE_CREATED_AT = datetime(2026, 11, 29, tzinfo=UTC)
REGISTRY_PREFIX = "models/registry"
ACTIVE_POINTER_BLOB = f"{REGISTRY_PREFIX}/active.json"
LATEST_CANDIDATE_BLOB = f"{REGISTRY_PREFIX}/candidates/latest.json"
HISTORY_PREFIX = f"{REGISTRY_PREFIX}/history"
BASELINE_JSON = Path(__file__).with_name("registry_data") / "baseline_coefficients.json"

SOURCE_REGISTRY = "registry"
SOURCE_LAST_GOOD = "registry_last_good"
SOURCE_BASELINE = "in_code_baseline"

ENABLED_ENV = "GBSV_NFL_COEFFICIENT_REGISTRY"
TTL_ENV = "GBSV_NFL_COEFFICIENT_REGISTRY_TTL_SECONDS"
LAST_GOOD_ENV = "GBSV_NFL_COEFFICIENT_LAST_GOOD_MAX_AGE_SECONDS"
DEFAULT_TTL_SECONDS = 300.0
DEFAULT_LAST_GOOD_MAX_AGE_SECONDS = 6 * 3600.0

GROUP_NAMES: tuple[str, ...] = (
    "joint",
    "fg_calibration",
    "qb_adjust",
    "segment_scores",
    "segment_params",
    "segment_calibration",
    "segment_outcome_calibration",
)
_VERSION_RE = r"^[0-9A-Za-z][0-9A-Za-z._-]{0,79}$"
_FEATURE_RE = re.compile(r"^[a-z][a-z0-9_]*$")

_M_JOINT = "gbsv_nfl.models.stats_joint_coefs"
_M_ENSEMBLE = "gbsv_nfl.models.stats_ensemble"
_M_QB = "gbsv_nfl.models.stats_qb_adjust"
_M_SEGCOEFS = "gbsv_nfl.models.segment_score_coefs"
_M_SEG = "gbsv_nfl.pipeline.board_preview_segments"

# Served constants, snapshotted at import (the baseline). (module, attribute).
_PRIMARY: tuple[tuple[str, str], ...] = (
    (_M_JOINT, "UNIT_LAMBDA"),
    (_M_JOINT, "UNIT_TAU_WEEKS"),
    (_M_JOINT, "UNIT_LOOKBACK_WEEKS"),
    (_M_JOINT, "JOINT_TOTAL_SD"),
    (_M_JOINT, "ENET_INTERCEPT"),
    (_M_JOINT, "ENET_COEFS"),
    (_M_JOINT, "STACK"),
    (_M_JOINT, "TOTAL_V3"),
    (_M_ENSEMBLE, "STACK_MARGIN_AVAIL"),
    (_M_JOINT, "CAL_COVER"),
    (_M_JOINT, "CAL_OVER"),
    (_M_JOINT, "CAL_METHOD"),
    (_M_JOINT, "CAL_MONEYLINE_MARKET"),
    (_M_JOINT, "CAL_MONEYLINE_METHOD"),
    (_M_QB, "REPLACEMENT_EPA"),
    (_M_QB, "SHRINK_DROPBACKS"),
    (_M_QB, "MARGIN_HALFLIFE"),
    (_M_QB, "TOTAL_HALFLIFE"),
    (_M_QB, "BACKUP_WINDOW"),
    (_M_QB, "BACKUP_MAX_STARTS"),
    (_M_QB, "MARGIN_STACK"),
    (_M_QB, "TOTAL_STACK"),
    (_M_QB, "STACK_RULE"),
    (_M_QB, "STACK_STATUS"),
    (_M_SEGCOEFS, "COEFS"),
    (_M_SEG, "SEGMENT_PARAMS"),
    (_M_SEG, "SEGMENT_CALIBRATION"),
    (_M_SEG, "SEGMENT_CALIBRATION_METHOD"),
    (_M_SEG, "SHRUNK_CALIBRATION"),
    (_M_SEG, "MC_TO_ANALYTIC_BETA"),
    (_M_SEG, "SEGMENT_FIRE_THRESHOLDS"),
    (_M_SEG, "SEGMENT_OUTCOME_CALIBRATION"),
    (_M_SEG, "SEGMENT_OUTCOME_CALIBRATION_METHOD"),
)
# Names other modules bind with ``from X import NAME`` (same name, same object). They are
# rebound together with the primary attribute when already imported; a module imported later
# reads the rebound primary. tests/unit/test_coefficient_registry.py scans for missed aliases.
_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    (_M_JOINT, "UNIT_LAMBDA"): ("gbsv_nfl.models.stats_joint",),
    (_M_JOINT, "UNIT_TAU_WEEKS"): ("gbsv_nfl.models.stats_joint",),
    (_M_JOINT, "UNIT_LOOKBACK_WEEKS"): ("gbsv_nfl.models.stats_joint",),
    (_M_JOINT, "ENET_INTERCEPT"): ("gbsv_nfl.models.stats_joint",),
    (_M_JOINT, "ENET_COEFS"): ("gbsv_nfl.models.stats_joint",),
    (_M_JOINT, "STACK"): ("gbsv_nfl.models.stats_joint",),
    (_M_JOINT, "TOTAL_V3"): ("gbsv_nfl.models.stats_joint",),
    (_M_JOINT, "JOINT_TOTAL_SD"): (_M_ENSEMBLE,),
    (_M_SEGCOEFS, "COEFS"): (
        "gbsv_nfl.models.segment_scores",
        "gbsv_nfl.models.segment_score_refit",
    ),
    (_M_SEG, "SEGMENT_PARAMS"): ("gbsv_nfl.models.segment_params_refit",),
}


def _module(name: str, *, load: bool) -> Any:
    if load:
        return importlib.import_module(name)
    return sys.modules.get(name)


_BASELINE_RUNTIME: dict[tuple[str, str], Any] = {
    key: copy.deepcopy(getattr(_module(key[0], load=True), key[1])) for key in _PRIMARY
}


def _b(module: str, attr: str) -> Any:
    return _BASELINE_RUNTIME[(module, attr)]


def _pair_key(key: tuple[str, str]) -> str:
    return f"{key[0]}/{key[1]}"


def _split_key(text: str) -> tuple[str, str]:
    seg, sep, market = text.partition("/")
    if not sep or not seg or not market:
        raise ValueError(f"expected '<segment>/<market>', got {text!r}")
    return seg, market


# --- schema ------------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _same_keys(name: str, got: Mapping[str, Any], want: Mapping[str, Any] | set[str]) -> None:
    expected = set(want)
    if set(got) != expected:
        raise ValueError(
            f"{name} keys differ from the served layout: missing "
            f"{sorted(expected - set(got))}, extra {sorted(set(got) - expected)}"
        )


class JointGroup(_Model):
    unit_lambda: float = Field(gt=0)
    unit_tau_weeks: float = Field(gt=0)
    unit_lookback_weeks: int = Field(gt=0)
    total_sd: float = Field(gt=0)
    v4: dict[str, float]
    enet_intercept: float
    enet_coefs: dict[str, float]
    stack: dict[str, float]
    total_v3: dict[str, float]

    @model_validator(mode="after")
    def _layout(self) -> JointGroup:
        _same_keys("joint.v4", self.v4, _b(_M_ENSEMBLE, "STACK_MARGIN_AVAIL"))
        _same_keys("joint.stack", self.stack, {"intercept", "enet", "v4"})
        _same_keys("joint.total_v3", self.total_v3, _b(_M_JOINT, "TOTAL_V3"))
        if not self.enet_coefs:
            raise ValueError("joint.enet_coefs is empty")
        bad = [k for k in self.enet_coefs if not _FEATURE_RE.match(k)]
        if bad:
            raise ValueError(f"joint.enet_coefs has invalid feature names: {bad[:5]}")
        return self


class PlattCalibration(_Model):
    a: float = Field(ge=0)
    b: float
    sd: float = Field(gt=0)


class MarketRelativeCalibration(_Model):
    a: float = Field(ge=0)
    sd: float = Field(gt=0)


class FgCalibrationGroup(_Model):
    cal_cover: PlattCalibration
    cal_over: PlattCalibration
    cal_method: str = Field(min_length=1)
    cal_moneyline_market: MarketRelativeCalibration
    cal_moneyline_method: str = Field(min_length=1)


class QbAdjustGroup(_Model):
    replacement_epa: float
    shrink_dropbacks: float = Field(gt=0)
    margin_halflife: float = Field(gt=0)
    total_halflife: float = Field(gt=0)
    backup_window: int = Field(gt=0)
    backup_max_starts: int = Field(gt=0)
    margin_stack: dict[str, float]
    total_stack: dict[str, float]
    stack_rule: str = Field(min_length=1)
    stack_status: str = Field(min_length=1)

    @model_validator(mode="after")
    def _layout(self) -> QbAdjustGroup:
        _same_keys("qb_adjust.margin_stack", self.margin_stack, _b(_M_QB, "MARGIN_STACK"))
        _same_keys("qb_adjust.total_stack", self.total_stack, _b(_M_QB, "TOTAL_STACK"))
        return self


class SegmentScoreBlock(_Model):
    alpha: int | float = Field(gt=0)
    coef: list[float]
    columns: list[str]
    intercept: float
    mean: list[float]
    scale: list[float]

    @model_validator(mode="after")
    def _layout(self) -> SegmentScoreBlock:
        n = len(self.columns)
        if not n or len(self.coef) != n or len(self.mean) != n or len(self.scale) != n:
            raise ValueError("segment score block lengths differ from its columns")
        if any(s <= 0 for s in self.scale):
            raise ValueError("segment score scale must be positive")
        return self


class SegmentScoresGroup(_Model):
    halflife_games: int | float = Field(gt=0)
    raw_means: dict[str, float]
    segments: dict[str, SegmentScoreBlock]
    trained_seasons: list[int] = Field(min_length=2, max_length=2)
    vars: list[str]

    @model_validator(mode="after")
    def _layout(self) -> SegmentScoresGroup:
        base = _b(_M_SEGCOEFS, "COEFS")
        if self.vars != list(base["vars"]):
            raise ValueError("segment_scores.vars differ from the served feature layout")
        _same_keys("segment_scores.raw_means", self.raw_means, set(self.vars))
        _same_keys("segment_scores.segments", self.segments, base["segments"])
        for seg, block in self.segments.items():
            if block.columns != list(base["segments"][seg]["columns"]):
                raise ValueError(f"segment_scores.{seg}.columns differ from the served layout")
        if self.trained_seasons[0] > self.trained_seasons[1]:
            raise ValueError("segment_scores.trained_seasons must be [first, last]")
        return self


class SegmentParamsGroup(_Model):
    params: dict[str, tuple[float, float, float, float, float]]

    @model_validator(mode="after")
    def _layout(self) -> SegmentParamsGroup:
        _same_keys("segment_params.params", self.params, _b(_M_SEG, "SEGMENT_PARAMS"))
        for seg, (kh, ka, sh, sa, rho) in self.params.items():
            if kh <= 0 or ka <= 0 or sh <= 0 or sa <= 0 or not -1 < rho < 1:
                raise ValueError(f"segment_params.{seg} out of range")
        if self.params["fg"][:2] != (1.0, 1.0):
            raise ValueError("FG shares must stay 1.0 (team totals sum to the game score)")
        return self


Thresholds = tuple[float, float, float, float]


class SegmentCalibrationGroup(_Model):
    entries: dict[str, tuple[float, float]]
    method: str = Field(min_length=1)
    shrunk_entries: list[str]
    mc_to_analytic_beta: dict[str, float]
    fire_thresholds: dict[str, Thresholds | None]

    @model_validator(mode="after")
    def _layout(self) -> SegmentCalibrationGroup:
        base_entries = {_pair_key(k) for k in _b(_M_SEG, "SEGMENT_CALIBRATION")}
        _same_keys("segment_calibration.entries", self.entries, base_entries)
        _same_keys(
            "segment_calibration.mc_to_analytic_beta",
            self.mc_to_analytic_beta,
            {_pair_key(k) for k in _b(_M_SEG, "MC_TO_ANALYTIC_BETA")},
        )
        _same_keys(
            "segment_calibration.fire_thresholds",
            self.fire_thresholds,
            {_pair_key(k) for k in _b(_M_SEG, "SEGMENT_FIRE_THRESHOLDS")},
        )
        if any(a < 0 for a, _ in self.entries.values()):
            raise ValueError("segment calibration slopes are clamped >= 0")
        if not set(self.shrunk_entries) <= base_entries:
            raise ValueError("segment_calibration.shrunk_entries must name calibration entries")
        for key, cuts in self.fire_thresholds.items():
            if cuts is not None and list(cuts) != sorted(cuts, reverse=True):
                raise ValueError(f"fire thresholds for {key} must be descending (5, 4, 3, 2)")
        return self


class SegmentOutcomeCalibrationGroup(_Model):
    entries: dict[str, float]
    method: str = Field(min_length=1)

    @field_validator("entries")
    @classmethod
    def _keys(cls, value: dict[str, float]) -> dict[str, float]:
        allowed = {"1h/moneyline", "1q/moneyline"}
        if not set(value) <= allowed or any(v < 0 for v in value.values()):
            raise ValueError(f"outcome calibration entries must be {sorted(allowed)}, >= 0")
        return value


class CoefficientGroups(_Model):
    joint: JointGroup
    fg_calibration: FgCalibrationGroup
    qb_adjust: QbAdjustGroup
    segment_scores: SegmentScoresGroup
    segment_params: SegmentParamsGroup
    segment_calibration: SegmentCalibrationGroup
    segment_outcome_calibration: SegmentOutcomeCalibrationGroup

    @model_validator(mode="after")
    def _absence_sign(self) -> CoefficientGroups:
        """Reject a joint set under which the served injury residual (fixed
        ``stats_residual.COEFS``) would make a team's own absences raise its margin."""
        violations = absence_sign_violations(self.joint)
        if violations:
            raise ValueError(
                "joint coefficients break the absence-sign invariant of the served injury "
                f"residual: {violations}"
            )
        return self


def absence_sign_violations(joint: JointGroup) -> dict[str, dict[str, float]]:
    """``stats_residual.absence_sign_violations`` for a joint group's base penalty."""
    from gbsv_nfl.models import stats_residual

    if stats_residual.COEFS is None:
        return {}
    base = stats_residual.base_injury_points_per_unit(joint.stack, joint.v4, joint.enet_coefs)
    return stats_residual.absence_sign_violations(base)


class GroupProvenance(_Model):
    method: str = Field(min_length=1)
    trained_seasons: list[int] | None = Field(default=None, min_length=2, max_length=2)
    evidence: str | None = None
    status: str = "SERVED"


class OwnerOverride(_Model):
    """A served value the owner chose over a pre-registered rule's output.

    A refit carries ``value`` forward unchanged (it records the rule's new output separately),
    so no automatic step or promotion ever undoes an owner decision.
    """

    path: str = Field(min_length=3)
    value: Any
    rule_output: Any
    adr: str
    set_on: str


def _aware(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware (UTC)")
    return value.astimezone(UTC)


class CoefficientSet(_Model):
    schema_version: Literal["gbsv-nfl-coefficients-v1"]
    version: str = Field(pattern=_VERSION_RE)
    created_at_utc: datetime
    kind: Literal["baseline", "refit_candidate"]
    parent_version: str | None = Field(default=None, pattern=_VERSION_RE)
    groups: CoefficientGroups
    provenance: dict[str, GroupProvenance]
    owner_overrides: list[OwnerOverride] = Field(default_factory=list)
    notes: str = ""

    _aware_created = field_validator("created_at_utc")(_aware)

    @model_validator(mode="after")
    def _consistency(self) -> CoefficientSet:
        _same_keys("provenance", self.provenance, set(GROUP_NAMES))
        if self.kind == "baseline" and self.version != BASELINE_VERSION:
            raise ValueError("only version '0' is the in-code baseline")
        if self.kind != "baseline" and self.version == BASELINE_VERSION:
            raise ValueError("version '0' is reserved for the in-code baseline")
        dumped = self.groups.model_dump(mode="json")
        seen: set[str] = set()
        for override in self.owner_overrides:
            if override.path in seen:
                raise ValueError(f"owner override {override.path} listed twice")
            seen.add(override.path)
            if get_path(dumped, override.path) != _jsonable(override.value):
                raise ValueError(f"owner override {override.path} does not match its value")
        return self


class ActivePointer(_Model):
    schema_version: Literal["gbsv-nfl-coefficient-pointer-v1"]
    version: str = Field(pattern=_VERSION_RE)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    promoted_at_utc: datetime
    previous_version: str | None = Field(default=None, pattern=_VERSION_RE)
    evidence_path: str | None = None
    action: Literal["promote", "rollback"]
    actor: str = Field(min_length=1, max_length=120)
    reason: str = Field(default="", max_length=2000)

    _aware_promoted = field_validator("promoted_at_utc")(_aware)


# --- paths ---------------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value))


def get_path(tree: Any, path: str) -> Any:
    """Value at a dotted path (``group.key.key``) of a JSON-like tree; KeyError if absent."""
    node = tree
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(path)
        node = node[part]
    return node


def set_path(tree: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node: Any = tree
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise KeyError(path)
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise KeyError(path)
    node[parts[-1]] = copy.deepcopy(value)


def coefficients_blob(version: str) -> str:
    return f"{REGISTRY_PREFIX}/{version}/coefficients.json"


def evaluation_blob(version: str) -> str:
    return f"{REGISTRY_PREFIX}/{version}/evaluation.json"


# --- baseline ------------------------------------------------------------------------------


def _pairs(mapping: Mapping[tuple[str, str], Any]) -> dict[str, Any]:
    return {_pair_key(k): (list(v) if isinstance(v, tuple) else v) for k, v in mapping.items()}


def _groups_from_runtime(values: Mapping[tuple[str, str], Any]) -> dict[str, Any]:
    def v(module: str, attr: str) -> Any:
        return copy.deepcopy(values[(module, attr)])

    return {
        "joint": {
            "unit_lambda": v(_M_JOINT, "UNIT_LAMBDA"),
            "unit_tau_weeks": v(_M_JOINT, "UNIT_TAU_WEEKS"),
            "unit_lookback_weeks": v(_M_JOINT, "UNIT_LOOKBACK_WEEKS"),
            "total_sd": v(_M_JOINT, "JOINT_TOTAL_SD"),
            "v4": v(_M_ENSEMBLE, "STACK_MARGIN_AVAIL"),
            "enet_intercept": v(_M_JOINT, "ENET_INTERCEPT"),
            "enet_coefs": v(_M_JOINT, "ENET_COEFS"),
            "stack": v(_M_JOINT, "STACK"),
            "total_v3": v(_M_JOINT, "TOTAL_V3"),
        },
        "fg_calibration": {
            "cal_cover": v(_M_JOINT, "CAL_COVER"),
            "cal_over": v(_M_JOINT, "CAL_OVER"),
            "cal_method": v(_M_JOINT, "CAL_METHOD"),
            "cal_moneyline_market": v(_M_JOINT, "CAL_MONEYLINE_MARKET"),
            "cal_moneyline_method": v(_M_JOINT, "CAL_MONEYLINE_METHOD"),
        },
        "qb_adjust": {
            "replacement_epa": v(_M_QB, "REPLACEMENT_EPA"),
            "shrink_dropbacks": v(_M_QB, "SHRINK_DROPBACKS"),
            "margin_halflife": v(_M_QB, "MARGIN_HALFLIFE"),
            "total_halflife": v(_M_QB, "TOTAL_HALFLIFE"),
            "backup_window": v(_M_QB, "BACKUP_WINDOW"),
            "backup_max_starts": v(_M_QB, "BACKUP_MAX_STARTS"),
            "margin_stack": v(_M_QB, "MARGIN_STACK"),
            "total_stack": v(_M_QB, "TOTAL_STACK"),
            "stack_rule": v(_M_QB, "STACK_RULE"),
            "stack_status": v(_M_QB, "STACK_STATUS"),
        },
        "segment_scores": v(_M_SEGCOEFS, "COEFS"),
        "segment_params": {"params": {k: list(p) for k, p in v(_M_SEG, "SEGMENT_PARAMS").items()}},
        "segment_calibration": {
            "entries": _pairs(v(_M_SEG, "SEGMENT_CALIBRATION")),
            "method": v(_M_SEG, "SEGMENT_CALIBRATION_METHOD"),
            "shrunk_entries": sorted(_pair_key(k) for k in v(_M_SEG, "SHRUNK_CALIBRATION")),
            "mc_to_analytic_beta": _pairs(v(_M_SEG, "MC_TO_ANALYTIC_BETA")),
            "fire_thresholds": _pairs(v(_M_SEG, "SEGMENT_FIRE_THRESHOLDS")),
        },
        "segment_outcome_calibration": {
            "entries": _pairs(v(_M_SEG, "SEGMENT_OUTCOME_CALIBRATION")),
            "method": v(_M_SEG, "SEGMENT_OUTCOME_CALIBRATION_METHOD"),
        },
    }


# Owner overrides in force in code (ADR_CALIBRATION_SHRINK / ADR_MODEL_FIXES_ROUND2 "Owner
# override", 2026-11-29): served value vs what the pre-registered rule outputs.
_BASELINE_OWNER_OVERRIDES: tuple[tuple[str, Any, Any, str], ...] = (
    ("fg_calibration.cal_cover.a", 0.31386, 0.0, "docs/decisions/ADR_CALIBRATION_SHRINK.md"),
    ("fg_calibration.cal_over.a", 0.03268, 0.0, "docs/decisions/ADR_CALIBRATION_SHRINK.md"),
    (
        "fg_calibration.cal_method",
        "platt_walk_forward_2018_2022",
        "platt_oof_shrunk_v1_2026_11_29",
        "docs/decisions/ADR_CALIBRATION_SHRINK.md",
    ),
    (
        "fg_calibration.cal_moneyline_market.a",
        1.0,
        0.0,
        "docs/decisions/ADR_MODEL_FIXES_ROUND2.md",
    ),
    (
        "fg_calibration.cal_moneyline_method",
        "fg_ml_raw_normal_owner_override_2026_11_29",
        "fg_ml_market_relative_oof_shrunk_v1_2026_11_29",
        "docs/decisions/ADR_MODEL_FIXES_ROUND2.md",
    ),
    (
        "segment_calibration.entries.fg/team_total",
        [0.1062, -0.0262],
        [0.0, -0.0262],
        "docs/decisions/ADR_CALIBRATION_SHRINK.md",
    ),
    (
        "segment_calibration.fire_thresholds.fg/team_total",
        [0.035, 0.0231, 0.0124, 0.0082],
        None,
        "docs/decisions/ADR_CALIBRATION_SHRINK.md",
    ),
    (
        "segment_calibration.shrunk_entries",
        [],
        ["fg/team_total"],
        "docs/decisions/ADR_CALIBRATION_SHRINK.md",
    ),
)

_BASELINE_PROVENANCE: dict[str, dict[str, Any]] = {
    "joint": {
        "method": "external research fit (prod_joint_fit.py), reproduced in-repo by joint_refit",
        "trained_seasons": [2016, 2022],
        "evidence": "docs/evaluation/joint_refit_2026-11-28/REPORT.md",
    },
    "fg_calibration": {
        "method": "slope-only Platt 2018-22 walk-forward OOF (owner override of the shrink rule)",
        "trained_seasons": [2018, 2022],
        "evidence": "docs/decisions/ADR_CALIBRATION_SHRINK.md",
    },
    "qb_adjust": {
        "method": "stacks dropped by rule qb_stack (model_fixes_round2_v1_2026_11_29)",
        "trained_seasons": [2016, 2022],
        "evidence": "docs/evaluation/model_fixes_2026-11-29/qb_adjust/results.json",
    },
    "segment_scores": {
        "method": "ridge team points, research prototype",
        "trained_seasons": [2015, 2025],
        "evidence": "docs/evaluation/segment_qb_refit_2026-11-29",
    },
    "segment_params": {
        "method": "1H/1Q shares by rule segment_shares (2016-22); SDs and rho from the research "
        "fit on 2015-2026 games",
        "trained_seasons": [2015, 2026],
        "evidence": "docs/evaluation/model_fixes_2026-11-29/segment_shares/results.json",
    },
    "segment_calibration": {
        "method": "segment Platt on 2023-24 MC probabilities (FG team total: owner override)",
        "trained_seasons": [2023, 2024],
        "evidence": "docs/decisions/ADR_CALIBRATION_SHRINK.md",
    },
    "segment_outcome_calibration": {
        "method": "slope-only Platt on 2017-22 OOF ridge predictions, positive-part shrunk",
        "trained_seasons": [2017, 2022],
        "evidence": "docs/evaluation/model_fixes_2026-11-29/segment_ml_calibration/results.json",
    },
}


def baseline_set() -> CoefficientSet:
    """Version ``"0"``: exactly the constants in code when this module was imported."""
    return CoefficientSet(
        schema_version=SCHEMA_VERSION,
        version=BASELINE_VERSION,
        created_at_utc=BASELINE_CREATED_AT,
        kind="baseline",
        parent_version=None,
        groups=CoefficientGroups.model_validate(_groups_from_runtime(_BASELINE_RUNTIME)),
        provenance={k: GroupProvenance.model_validate(v) for k, v in _BASELINE_PROVENANCE.items()},
        owner_overrides=[
            OwnerOverride(path=p, value=v, rule_output=r, adr=a, set_on="2026-11-29")
            for p, v, r, a in _BASELINE_OWNER_OVERRIDES
        ],
        notes="in-code constants (version 0); generated by coefficient_registry.baseline_set",
    )


def canonical_bytes(model: BaseModel | Mapping[str, Any]) -> bytes:
    """Deterministic UTF-8 JSON (sorted keys, 2-space indent, trailing newline)."""
    body = model.model_dump(mode="json") if isinstance(model, BaseModel) else model
    return (json.dumps(body, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def groups_sha256(cs: CoefficientSet) -> str:
    """Digest of the served values only (identical groups -> identical digest)."""
    return sha256_hex(canonical_bytes(cs.groups))


def parse_set(data: bytes) -> CoefficientSet:
    return CoefficientSet.model_validate_json(data)


def parse_pointer(data: bytes) -> ActivePointer:
    return ActivePointer.model_validate_json(data)


# --- install -------------------------------------------------------------------------------


def runtime_values(groups: CoefficientGroups) -> dict[tuple[str, str], Any]:
    """Primary (module, attribute) -> the Python object production reads (types as in code)."""
    g = groups.model_dump(mode="python")
    j, c, q = g["joint"], g["fg_calibration"], g["qb_adjust"]
    seg_cal = g["segment_calibration"]
    return {
        (_M_JOINT, "UNIT_LAMBDA"): j["unit_lambda"],
        (_M_JOINT, "UNIT_TAU_WEEKS"): j["unit_tau_weeks"],
        (_M_JOINT, "UNIT_LOOKBACK_WEEKS"): j["unit_lookback_weeks"],
        (_M_JOINT, "JOINT_TOTAL_SD"): j["total_sd"],
        (_M_JOINT, "ENET_INTERCEPT"): j["enet_intercept"],
        (_M_JOINT, "ENET_COEFS"): dict(j["enet_coefs"]),
        (_M_JOINT, "STACK"): dict(j["stack"]),
        (_M_JOINT, "TOTAL_V3"): dict(j["total_v3"]),
        (_M_ENSEMBLE, "STACK_MARGIN_AVAIL"): dict(j["v4"]),
        (_M_JOINT, "CAL_COVER"): dict(c["cal_cover"]),
        (_M_JOINT, "CAL_OVER"): dict(c["cal_over"]),
        (_M_JOINT, "CAL_METHOD"): c["cal_method"],
        (_M_JOINT, "CAL_MONEYLINE_MARKET"): dict(c["cal_moneyline_market"]),
        (_M_JOINT, "CAL_MONEYLINE_METHOD"): c["cal_moneyline_method"],
        (_M_QB, "REPLACEMENT_EPA"): q["replacement_epa"],
        (_M_QB, "SHRINK_DROPBACKS"): q["shrink_dropbacks"],
        (_M_QB, "MARGIN_HALFLIFE"): q["margin_halflife"],
        (_M_QB, "TOTAL_HALFLIFE"): q["total_halflife"],
        (_M_QB, "BACKUP_WINDOW"): q["backup_window"],
        (_M_QB, "BACKUP_MAX_STARTS"): q["backup_max_starts"],
        (_M_QB, "MARGIN_STACK"): dict(q["margin_stack"]),
        (_M_QB, "TOTAL_STACK"): dict(q["total_stack"]),
        (_M_QB, "STACK_RULE"): q["stack_rule"],
        (_M_QB, "STACK_STATUS"): q["stack_status"],
        (_M_SEGCOEFS, "COEFS"): copy.deepcopy(g["segment_scores"]),
        (_M_SEG, "SEGMENT_PARAMS"): {
            k: tuple(float(x) for x in p) for k, p in g["segment_params"]["params"].items()
        },
        (_M_SEG, "SEGMENT_CALIBRATION"): {
            _split_key(k): (float(a), float(b)) for k, (a, b) in seg_cal["entries"].items()
        },
        (_M_SEG, "SEGMENT_CALIBRATION_METHOD"): seg_cal["method"],
        (_M_SEG, "SHRUNK_CALIBRATION"): frozenset(_split_key(k) for k in seg_cal["shrunk_entries"]),
        (_M_SEG, "MC_TO_ANALYTIC_BETA"): {
            _split_key(k): float(v) for k, v in seg_cal["mc_to_analytic_beta"].items()
        },
        (_M_SEG, "SEGMENT_FIRE_THRESHOLDS"): {
            _split_key(k): (None if v is None else tuple(float(x) for x in v))
            for k, v in seg_cal["fire_thresholds"].items()
        },
        (_M_SEG, "SEGMENT_OUTCOME_CALIBRATION"): {
            _split_key(k): float(v) for k, v in g["segment_outcome_calibration"]["entries"].items()
        },
        (_M_SEG, "SEGMENT_OUTCOME_CALIBRATION_METHOD"): g["segment_outcome_calibration"]["method"],
    }


def _derived(values: Mapping[tuple[str, str], Any]) -> dict[tuple[str, str], Any]:
    """Module constants computed from served constants at import time (recomputed here)."""
    cover, over = values[(_M_JOINT, "CAL_COVER")], values[(_M_JOINT, "CAL_OVER")]
    sigma_m, sigma_t = float(cover["sd"]), float(over["sd"])
    out: dict[tuple[str, str], Any] = {}
    for mod in (
        "gbsv_nfl.pipeline.board_pricing",
        "gbsv_nfl.pipeline.board_preview",
        "gbsv_nfl.pipeline.board_sides",
        "gbsv_nfl.evaluation.stats_card_source",
    ):
        out[(mod, "FG_SIGMA_MARGIN")] = sigma_m
    for mod in ("gbsv_nfl.pipeline.board_pricing", "gbsv_nfl.evaluation.stats_card_source"):
        out[(mod, "FG_SIGMA_TOTAL")] = sigma_t
    out[("gbsv_nfl.pipeline.board_pricing", "FG_CALIBRATION_METHOD")] = values[
        (_M_JOINT, "CAL_METHOD")
    ]
    for mod in ("gbsv_nfl.pipeline.board_pricing", _M_SEG):
        out[(mod, "FG_ML_CALIBRATION_METHOD")] = values[(_M_JOINT, "CAL_MONEYLINE_METHOD")]
    coefs = values[(_M_SEGCOEFS, "COEFS")]
    out[("gbsv_nfl.models.segment_scores", "HALFLIFE")] = float(coefs["halflife_games"])
    out[("gbsv_nfl.models.segment_scores", "VARS")] = tuple(coefs["vars"])
    residual = sys.modules.get("gbsv_nfl.models.stats_residual")
    if residual is not None:
        base = residual.base_injury_points_per_unit(
            values[(_M_JOINT, "STACK")],
            values[(_M_ENSEMBLE, "STACK_MARGIN_AVAIL")],
            values[(_M_JOINT, "ENET_COEFS")],
        )
        out[("gbsv_nfl.models.stats_residual", "BASE_INJURY_POINTS_PER_UNIT")] = base
        out[("gbsv_nfl.models.stats_residual", "ABSENCE_UPPER_BOUNDS")] = (
            residual.absence_upper_bounds(base)
        )
    return out


_install_lock = threading.RLock()


def install(groups: CoefficientGroups) -> None:
    """Rebind every served constant (primary, known aliases, derived) to ``groups``.

    Primary modules are imported; alias/derived modules are rebound only if already imported
    (a later import reads the rebound primary). Values are validated before anything changes.
    """
    values = runtime_values(groups)
    bindings: list[tuple[Any, str, Any]] = []
    for key, value in values.items():
        bindings.append((_module(key[0], load=True), key[1], value))
        for alias in _ALIASES.get(key, ()):
            mod = _module(alias, load=False)
            if mod is not None:
                bindings.append((mod, key[1], value))
    for (name, attr), value in _derived(values).items():
        mod = _module(name, load=False)
        if mod is not None:
            bindings.append((mod, attr, value))
    with _install_lock:
        for mod, attr, value in bindings:
            setattr(mod, attr, value)


def restore_baseline() -> None:
    install(CoefficientGroups.model_validate(_groups_from_runtime(_BASELINE_RUNTIME)))


def live_groups() -> CoefficientGroups:
    """What the process serves right now, read back from the module attributes."""
    values = {key: getattr(_module(key[0], load=True), key[1]) for key in _PRIMARY}
    return CoefficientGroups.model_validate(_groups_from_runtime(values))


# --- runtime -------------------------------------------------------------------------------


class RegistryReader(Protocol):
    def download_blob(self, name: str) -> bytes | None: ...


class RegistryStore(RegistryReader, Protocol):
    def download_blob_with_etag(self, name: str) -> tuple[bytes, str] | None: ...

    def upload_blob(self, name: str, data: bytes) -> None: ...

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None: ...


@dataclass(frozen=True)
class CoefficientStatus:
    version: str
    source: str
    sha256: str | None
    groups_sha256: str | None
    promoted_at_utc: str | None
    checked_at_utc: str
    fallback_reason: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "coefficient_version": self.version,
            "coefficient_source": self.source,
            "coefficient_sha256": self.sha256,
            "coefficient_groups_sha256": self.groups_sha256,
            "coefficient_promoted_at_utc": self.promoted_at_utc,
            "coefficient_checked_at_utc": self.checked_at_utc,
            "coefficient_fallback_reason": self.fallback_reason,
        }


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        return default
    return value if value >= 0 else default


def registry_enabled() -> bool:
    return os.environ.get(ENABLED_ENV, "on").strip().lower() not in {"off", "false", "0"}


_BASELINE_GROUPS_SHA: str | None = None


def _baseline_groups_sha() -> str:
    global _BASELINE_GROUPS_SHA
    if _BASELINE_GROUPS_SHA is None:
        _BASELINE_GROUPS_SHA = groups_sha256(baseline_set())
    return _BASELINE_GROUPS_SHA


@dataclass
class CoefficientRuntime:
    """TTL-cached loader of the active coefficient set (one per process)."""

    monotonic: Callable[[], float] = time.monotonic
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    _status: CoefficientStatus | None = None
    _installed_sha: str | None = None  # sha of the registry file installed; None = in code
    _loaded_mono: float | None = None
    _last_good_mono: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def status(self) -> CoefficientStatus:
        return self._status or self._baseline_status("not checked yet", installed=False)

    def reset(self) -> None:
        with self._lock:
            if self._installed_sha is not None:
                restore_baseline()
            self._status = None
            self._installed_sha = None
            self._loaded_mono = self._last_good_mono = None

    def _baseline_status(self, reason: str | None, *, installed: bool = True) -> CoefficientStatus:
        if installed and self._installed_sha is not None:
            restore_baseline()
            self._installed_sha = None
        return CoefficientStatus(
            version=BASELINE_VERSION,
            source=SOURCE_BASELINE,
            sha256=None,
            groups_sha256=_baseline_groups_sha(),
            promoted_at_utc=None,
            checked_at_utc=self.clock().isoformat(),
            fallback_reason=reason,
        )

    def ensure_active(
        self, store: RegistryReader | None, *, force: bool = False
    ) -> CoefficientStatus:
        with self._lock:
            now = self.monotonic()
            ttl = _env_float(TTL_ENV, DEFAULT_TTL_SECONDS)
            if (
                not force
                and self._status is not None
                and self._loaded_mono is not None
                and now - self._loaded_mono < ttl
            ):
                return self._status
            status = self._refresh(store, now)
            previous = self._status
            self._status, self._loaded_mono = status, now
            if previous is None or (previous.version, previous.source) != (
                status.version,
                status.source,
            ):
                log = logger.warning if status.fallback_reason else logger.info
                log(
                    "COEFFICIENTS_ACTIVE version=%s source=%s sha256=%s reason=%s",
                    status.version,
                    status.source,
                    status.sha256,
                    status.fallback_reason,
                )
            return status

    def _refresh(self, store: RegistryReader | None, now: float) -> CoefficientStatus:
        if not registry_enabled():
            return self._baseline_status(f"registry disabled ({ENABLED_ENV})")
        if store is None:
            return self._baseline_status("blob persistence not configured")
        try:
            raw_pointer = store.download_blob(ACTIVE_POINTER_BLOB)
        except Exception as error:
            return self._read_failed(f"active pointer unreadable: {type(error).__name__}", now)
        if raw_pointer is None:
            return self._baseline_status("no active pointer")
        try:
            pointer = parse_pointer(raw_pointer)
        except ValidationError as error:
            return self._invalid(f"active pointer invalid: {error.error_count()} error(s)")
        if pointer.version == BASELINE_VERSION:
            status = self._baseline_status(None)
            return CoefficientStatus(
                version=BASELINE_VERSION,
                source=SOURCE_REGISTRY,
                sha256=pointer.sha256,
                groups_sha256=status.groups_sha256,
                promoted_at_utc=pointer.promoted_at_utc.isoformat(),
                checked_at_utc=status.checked_at_utc,
            )
        if pointer.sha256 == self._installed_sha and self._status is not None:
            self._last_good_mono = now
            return CoefficientStatus(
                **{**self._status.__dict__, "source": SOURCE_REGISTRY, "fallback_reason": None}
                | {"checked_at_utc": self.clock().isoformat()}
            )
        try:
            data = store.download_blob(coefficients_blob(pointer.version))
        except Exception as error:
            return self._read_failed(f"coefficients unreadable: {type(error).__name__}", now)
        if data is None:
            return self._invalid(f"coefficients for version {pointer.version} missing")
        if sha256_hex(data) != pointer.sha256:
            return self._invalid(f"coefficients for version {pointer.version} fail sha256")
        try:
            cs = parse_set(data)
        except ValidationError as error:
            return self._invalid(f"coefficients invalid: {error.error_count()} error(s)")
        if cs.version != pointer.version:
            return self._invalid("coefficients version differs from the pointer")
        install(cs.groups)
        self._installed_sha = pointer.sha256
        self._last_good_mono = now
        return CoefficientStatus(
            version=cs.version,
            source=SOURCE_REGISTRY,
            sha256=pointer.sha256,
            groups_sha256=groups_sha256(cs),
            promoted_at_utc=pointer.promoted_at_utc.isoformat(),
            checked_at_utc=self.clock().isoformat(),
        )

    def _invalid(self, reason: str) -> CoefficientStatus:
        return self._baseline_status(reason)

    def _read_failed(self, reason: str, now: float) -> CoefficientStatus:
        max_age = _env_float(LAST_GOOD_ENV, DEFAULT_LAST_GOOD_MAX_AGE_SECONDS)
        if (
            self._installed_sha is not None
            and self._status is not None
            and self._last_good_mono is not None
            and now - self._last_good_mono <= max_age
        ):
            return CoefficientStatus(
                **{
                    **self._status.__dict__,
                    "source": SOURCE_LAST_GOOD,
                    "fallback_reason": reason,
                    "checked_at_utc": self.clock().isoformat(),
                }
            )
        return self._baseline_status(reason)


RUNTIME = CoefficientRuntime()
_UNSET: Any = object()


def ensure_active_coefficients(
    store: RegistryReader | None = _UNSET, *, force: bool = False
) -> CoefficientStatus:
    """Install the active registry set (TTL cached) or fall back; never raises."""
    try:
        if store is _UNSET:
            from gbsv_nfl.storage.blob_sync import open_container

            try:
                store = open_container()
            except Exception as error:  # cannot build a client: same as unreadable
                logger.warning("COEFFICIENT_REGISTRY open failed: %s", type(error).__name__)
                store = _FailingReader(type(error).__name__)
        return RUNTIME.ensure_active(store, force=force)
    except Exception as error:  # the board must never fail on the registry
        logger.exception("COEFFICIENT_REGISTRY_FAILED: %s", type(error).__name__)
        return RUNTIME.status()


@dataclass(frozen=True)
class _FailingReader:
    error: str

    def download_blob(self, name: str) -> bytes | None:
        raise RuntimeError(f"registry store unavailable: {self.error}")


def current_status() -> CoefficientStatus:
    return RUNTIME.status()


def committed_baseline_json() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    return loaded
