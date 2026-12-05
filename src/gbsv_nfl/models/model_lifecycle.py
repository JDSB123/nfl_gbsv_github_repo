"""Promotion gate, promote and rollback for the coefficient registry.

The pre-registered rule (``PROMOTION_RULE``, mirrored in ``registry_data/promotion_rule.json``
and pinned equal by a test) was committed before any scheduled refit ran:

* Every candidate is scored against the active set on a **season-ordered holdout the candidate
  never trained on**: the last ``holdout_seasons`` seasons with completed games (the current
  season through its last fully completed week). Training uses only earlier seasons.
* For each metric, the per-row loss difference ``candidate - active`` is summarised by its mean
  and ``se = max(iid SE, (season, week) cluster-robust SE with G/(G-1))``
  (``model_fixes_round2.mean_se_raw``, full precision).
* A metric **FAILS** iff ``mean > z_crit * se`` (worse beyond 1.96 SE), is
  **INSUFFICIENT_ROWS** below its ``min_rows``, and otherwise **PASSES**. Nothing is rounded
  before the decision.
* Calibration slopes of a candidate are the ADR_CALIBRATION_SHRINK positive-part rule's output on
  training out-of-fold rows (``calibration_shrink.RULE_ID``). Owner overrides are carried forward
  unchanged and never altered by a refit or a promotion.
* A candidate is **promotable** only if every metric passes, it differs from the active set, the
  active-projection consistency check passes, and its evaluation was made against the version
  that is still active.

Promotion is never automatic unless ``GBSV_NFL_REFIT_AUTO_PROMOTE=true`` (default off). The
active pointer is replaced with a conditional (ETag) write, so a concurrent change makes the
promote/rollback fail with nothing changed.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gbsv_nfl.models import coefficient_registry as reg

logger = logging.getLogger(__name__)

RULE_ID = "coefficient_promotion_gate_v1_2026_11_29"
Z_CRIT = 1.959963984540054  # two-sided 95% (calibration_shrink.Z_CRIT)
AUTO_PROMOTE_ENV = "GBSV_NFL_REFIT_AUTO_PROMOTE"
PROMOTION_RULE_JSON = Path(__file__).with_name("registry_data") / "promotion_rule.json"

PASS = "PASS"
FAIL = "FAIL"
INSUFFICIENT = "INSUFFICIENT_ROWS"
INVALID = "INVALID"

_FG = ("joint", "qb_adjust")
METRICS: dict[str, dict[str, Any]] = {
    "fg_margin_abs_error": {
        "groups": list(_FG),
        "loss": "|served margin - final margin| per game",
        "min_rows": 200,
    },
    "fg_total_abs_error": {
        "groups": list(_FG),
        "loss": "|served total - final total| per game",
        "min_rows": 200,
    },
    "fg_cover_log_loss": {
        "groups": ["fg_calibration", *_FG],
        "loss": "log loss of sigmoid(a * (margin - close) / sd) for home cover, pushes excluded",
        "min_rows": 200,
    },
    "fg_over_log_loss": {
        "groups": ["fg_calibration", *_FG],
        "loss": "log loss of sigmoid(a * (total - close) / sd) for over, pushes excluded",
        "min_rows": 200,
    },
    "fg_moneyline_log_loss": {
        "groups": ["fg_calibration", *_FG],
        "loss": "log loss of the market-relative home-win value probability vs the nflverse "
        "closing two-way no-vig, ties and unpriced games excluded",
        "min_rows": 200,
    },
    **{
        f"seg_{seg}_{part}_nll": {
            "groups": ["segment_params", *_FG],
            "loss": f"discrete Normal NLL of the {seg.upper()} {part} (share x FG projection)",
            "min_rows": 200,
        }
        for seg in ("1h", "1q")
        for part in ("home", "away", "margin", "total")
    },
    **{
        f"seg_{seg}_points_abs_error": {
            "groups": ["segment_scores"],
            "loss": f"|ridge {seg.upper()} team points - actual| per team-game row",
            "min_rows": 400,
        }
        for seg in ("1h", "1q")
    },
    **{
        f"seg_{seg}_moneyline_log_loss": {
            "groups": ["segment_outcome_calibration", "segment_scores"],
            "loss": f"log loss of the {seg.upper()} stats-only home-lead probability "
            "(ties excluded)",
            "min_rows": 200,
        }
        for seg in ("1h", "1q")
    },
}

PROMOTION_RULE: dict[str, Any] = {
    "id": RULE_ID,
    "adr": "docs/decisions/ADR_MODEL_LIFECYCLE.md",
    "committed_before_first_scheduled_refit": True,
    "z_crit": Z_CRIT,
    "holdout": {
        "holdout_seasons": 2,
        "definition": "the last holdout_seasons seasons with completed games; the current season "
        "only through its last week whose games are all final in games.csv and present in pbp",
        "order": "season-ordered (never random); training = first_train_season .. first "
        "holdout season - 1",
        "first_train_season": 2016,
        "first_feature_season": 2015,
    },
    "standard_error": "max(iid paired SE, cluster-robust SE by (season, week) with G/(G-1))",
    "decision": "per metric: INSUFFICIENT_ROWS if n < min_rows; FAIL iff mean(loss_candidate - "
    "loss_active) > z_crit * se (full precision, never rounded before deciding); else PASS",
    "metrics": METRICS,
    "calibration_slopes": "candidate slopes are the ADR_CALIBRATION_SHRINK positive-part rule "
    "(positive_part_shrink_z1.96_oof_v1) on training out-of-fold rows; FG moneyline uses the "
    "same shrink on the market-relative offset model",
    "owner_overrides": "carried forward unchanged (value of the active set); the rule's new "
    "output is recorded in evaluation.json only; promotion never changes them",
    "not_refittable": "1H/1Q spread/total/moneyline/team-total SEGMENT_CALIBRATION entries and "
    "fire thresholds (no historical 1H/1Q prices in the repo or nflverse) are carried forward",
    "promotable": "every metric PASS, candidate groups differ from the active set, active "
    "projection consistency check PASS, evaluation made against the currently active version",
    "auto_promote": {"env": AUTO_PROMOTE_ENV, "default": False},
    "serving_parity": "both sets are scored on what the board serves: predict output, the "
    "replayed QB/injury and red-zone residuals and the public one-decimal projection; segment "
    "ridge with each set's raw_means fallback and the zero floor; each set's own margin SDs. "
    "The consistency check compares the active set with the replay's pred_* and served_*. A "
    "serving stage the replay cannot reproduce makes any changed FG-projection group (joint, "
    "qb_adjust, fg_calibration, segment_params, segment_calibration) unpromotable. Roster "
    "strength (owner amendment 2026-12-02) counts as reproduced when every holdout replay row "
    "carries the key-player variant injury_report_key_players_v1: the board path with no ESPN "
    "roster, i.e. non-QB contributors (snap share over their last 6 games x position weight) "
    "listed Out/Doubtful on that week's injury report, scored identically for both sets; the "
    "live ESPN reserve/departure component has no point-in-time history and is not scored",
    "absence_sign": "a set under which the fixed stats_residual absence coefficients exceed "
    "their bounds (own absences would raise a team's margin) is rejected by the schema; a "
    "refit that produces one carries joint and qb_adjust forward and is not promotable",
}


class PromotionError(RuntimeError):
    """A promote/rollback was refused; the active pointer is unchanged."""


def committed_rule_json() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(PROMOTION_RULE_JSON.read_text(encoding="utf-8"))
    return loaded


def auto_promote_enabled() -> bool:
    return os.environ.get(AUTO_PROMOTE_ENV, "").strip().lower() == "true"


# --- decisions ------------------------------------------------------------------------------


def metric_decision(stats: Mapping[str, float | int], min_rows: int, z: float = Z_CRIT) -> str:
    """PASS / FAIL / INSUFFICIENT_ROWS / INVALID for one paired loss difference."""
    n = int(stats["n"])
    if n < min_rows:
        return INSUFFICIENT
    mean, se = float(stats["mean"]), float(stats["se"])
    if not math.isfinite(mean) or math.isnan(se) or se < 0:
        return INVALID
    return FAIL if mean > z * se else PASS


def gate(
    metrics: Mapping[str, Mapping[str, Any]],
    *,
    changed_groups: Sequence[str],
    consistency_ok: bool,
    blocked: Sequence[str] = (),
) -> dict[str, Any]:
    """Overall decision from per-metric ``diff`` stats (``mean_se_raw`` output).

    ``blocked``: refusals found outside the metrics (a serving stage the replay cannot
    reproduce for a changed group, a rejected refit); each one makes the candidate
    unpromotable and is listed in ``reasons``."""
    decisions: dict[str, str] = {}
    for name, spec in METRICS.items():
        block = metrics.get(name)
        if block is None or block.get("diff") is None:
            decisions[name] = INSUFFICIENT
            continue
        decisions[name] = metric_decision(block["diff"], int(spec["min_rows"]))
    reasons = [f"{name}: {d}" for name, d in decisions.items() if d != PASS]
    if not changed_groups:
        reasons.append("candidate equals the active set (nothing to promote)")
    if not consistency_ok:
        reasons.append("active projection does not reproduce the replay (consistency check)")
    reasons.extend(blocked)
    by_group: dict[str, list[str]] = {g: [] for g in reg.GROUP_NAMES}
    for name, spec in METRICS.items():
        for group in spec["groups"]:
            by_group[group].append(decisions[name])
    return {
        "rule_id": RULE_ID,
        "metric_decisions": decisions,
        "group_decisions": {
            g: (PASS if all(d == PASS for d in ds) else FAIL if FAIL in ds else INSUFFICIENT)
            if ds
            else "NOT_SCORED_CARRIED_FORWARD"
            for g, ds in by_group.items()
        },
        "changed_groups": list(changed_groups),
        "promotable": not reasons,
        "reasons": reasons,
    }


def changed_groups(candidate: reg.CoefficientSet, active: reg.CoefficientSet) -> list[str]:
    a = active.groups.model_dump(mode="json")
    c = candidate.groups.model_dump(mode="json")
    return [g for g in reg.GROUP_NAMES if a[g] != c[g]]


# --- registry IO ---------------------------------------------------------------------------


def _conflict_types() -> tuple[type[BaseException], ...]:
    from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

    return (ResourceExistsError, ResourceModifiedError)


def read_active(store: reg.RegistryStore) -> tuple[reg.ActivePointer | None, str | None]:
    """(pointer, etag); (None, None) when no pointer exists (baseline in force)."""
    got = store.download_blob_with_etag(reg.ACTIVE_POINTER_BLOB)
    if got is None:
        return None, None
    data, etag = got
    return reg.parse_pointer(data), etag


def load_set(store: reg.RegistryReader, version: str) -> tuple[reg.CoefficientSet, bytes]:
    if version == reg.BASELINE_VERSION:
        data = reg.canonical_bytes(reg.baseline_set())
        return reg.baseline_set(), data
    data_or_none = store.download_blob(reg.coefficients_blob(version))
    if data_or_none is None:
        raise PromotionError(f"version {version} has no coefficients.json in the registry")
    cs = reg.parse_set(data_or_none)
    if cs.version != version:
        raise PromotionError(f"coefficients.json of {version} names version {cs.version}")
    return cs, data_or_none


def active_set(store: reg.RegistryStore) -> tuple[reg.CoefficientSet, str]:
    """(active set, its sha256); the baseline when no pointer exists."""
    pointer, _ = read_active(store)
    if pointer is None:
        base = reg.baseline_set()
        return base, reg.sha256_hex(reg.canonical_bytes(base))
    cs, data = load_set(store, pointer.version)
    sha = reg.sha256_hex(data)
    if sha != pointer.sha256:
        raise PromotionError(f"active version {pointer.version} fails its sha256")
    return cs, sha


def write_immutable(store: reg.RegistryStore, name: str, data: bytes) -> bool:
    """Create ``name`` once; True if written, False if identical bytes already exist."""
    try:
        store.upload_blob_with_etag(name, data, None)
        return True
    except _conflict_types():
        existing = store.download_blob(name)
        if existing == data:
            return False
        raise PromotionError(f"{name} already exists with different content (immutable)") from None


def ensure_baseline_registered(store: reg.RegistryStore) -> str:
    """Write ``0/coefficients.json`` (the in-code baseline) if missing; returns its sha256."""
    data = reg.canonical_bytes(reg.baseline_set())
    write_immutable(store, reg.coefficients_blob(reg.BASELINE_VERSION), data)
    return reg.sha256_hex(data)


def _history_name(when: datetime, action: str, version: str) -> str:
    return f"{reg.HISTORY_PREFIX}/{when.strftime('%Y%m%dT%H%M%S%fZ')}_{action}_{version}.json"


def _swap_pointer(
    store: reg.RegistryStore, pointer: reg.ActivePointer, etag: str | None
) -> reg.ActivePointer:
    data = reg.canonical_bytes(pointer)
    try:
        store.upload_blob_with_etag(reg.ACTIVE_POINTER_BLOB, data, etag)
    except _conflict_types():
        raise PromotionError(
            "active pointer changed concurrently; nothing was changed (re-read and retry)"
        ) from None
    record = {"pointer": pointer.model_dump(mode="json"), "replaced_etag": etag}
    try:
        store.upload_blob(
            _history_name(pointer.promoted_at_utc, pointer.action, pointer.version),
            reg.canonical_bytes(record),
        )
    except Exception as error:  # the pointer is the source of truth; history is audit only
        logger.warning("MODEL_REGISTRY_HISTORY_WRITE_FAILED: %s", type(error).__name__)
    logger.warning(
        "MODEL_REGISTRY_%s version=%s previous=%s actor=%s",
        pointer.action.upper(),
        pointer.version,
        pointer.previous_version,
        pointer.actor,
    )
    return pointer


def promote(
    store: reg.RegistryStore,
    version: str,
    *,
    actor: str,
    reason: str = "",
    now: datetime | None = None,
) -> reg.ActivePointer:
    """Point ``active.json`` at a gated candidate. Refuses unless its evaluation passed the
    pre-registered gate against the version that is active right now."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    if version == reg.BASELINE_VERSION:
        raise PromotionError("version 0 is the baseline: use rollback --to 0")
    pointer, etag = read_active(store)
    current = reg.BASELINE_VERSION if pointer is None else pointer.version
    if version == current:
        raise PromotionError(f"version {version} is already active")
    _candidate, data = load_set(store, version)
    raw_eval = store.download_blob(reg.evaluation_blob(version))
    if raw_eval is None:
        raise PromotionError(f"version {version} has no evaluation.json; it cannot be promoted")
    evaluation = json.loads(raw_eval)
    if evaluation.get("candidate_version") != version:
        raise PromotionError("evaluation.json belongs to another version")
    if evaluation.get("candidate_sha256") != reg.sha256_hex(data):
        raise PromotionError("evaluation.json was made for different coefficients (sha256)")
    gate_out = evaluation.get("gate") or {}
    if gate_out.get("rule_id") != RULE_ID or gate_out.get("promotable") is not True:
        raise PromotionError(
            f"version {version} did not pass gate {RULE_ID}: {gate_out.get('reasons')}"
        )
    if evaluation.get("active_version") != current:
        raise PromotionError(
            f"version {version} was evaluated against {evaluation.get('active_version')}, "
            f"but {current} is active now; rerun the refit"
        )
    if pointer is None:
        ensure_baseline_registered(store)
    new = reg.ActivePointer(
        schema_version=reg.POINTER_SCHEMA_VERSION,
        version=version,
        sha256=reg.sha256_hex(data),
        promoted_at_utc=now,
        previous_version=current,
        evidence_path=reg.evaluation_blob(version),
        action="promote",
        actor=actor,
        reason=reason,
    )
    return _swap_pointer(store, new, etag)


def rollback(
    store: reg.RegistryStore,
    *,
    actor: str,
    to_version: str | None = None,
    reason: str = "",
    now: datetime | None = None,
) -> reg.ActivePointer:
    """Point ``active.json`` back at ``to_version`` (default: the pointer's previous version).

    Only the baseline or a version that the registry history shows was active may be targeted.
    No gate: rollback returns to a set that was already served.
    """
    now = (now or datetime.now(UTC)).astimezone(UTC)
    pointer, etag = read_active(store)
    current = reg.BASELINE_VERSION if pointer is None else pointer.version
    target = to_version or (pointer.previous_version if pointer is not None else None)
    if target is None:
        raise PromotionError("nothing to roll back to (no previous version)")
    if target == current:
        raise PromotionError(f"version {target} is already active")
    if pointer is None and target != reg.BASELINE_VERSION:
        raise PromotionError("no active pointer: only the baseline (0) is a valid target")
    if target == reg.BASELINE_VERSION:
        sha = ensure_baseline_registered(store)
    else:
        if pointer is None or (
            target != pointer.previous_version and not _was_active(store, target)
        ):
            raise PromotionError(f"version {target} was never active; promote it instead")
        _, data = load_set(store, target)
        sha = reg.sha256_hex(data)
    new = reg.ActivePointer(
        schema_version=reg.POINTER_SCHEMA_VERSION,
        version=target,
        sha256=sha,
        promoted_at_utc=now,
        previous_version=current,
        evidence_path=None if target == reg.BASELINE_VERSION else reg.evaluation_blob(target),
        action="rollback",
        actor=actor,
        reason=reason,
    )
    return _swap_pointer(store, new, etag)


def history_names(store: Any) -> list[str]:
    """Registry history blob names (prefix listing when the store supports it)."""
    prefix = f"{reg.HISTORY_PREFIX}/"
    client = getattr(store, "container_client", None)
    lister = getattr(client, "list_blob_names", None)
    if lister is not None:
        return sorted(str(n) for n in lister(name_starts_with=prefix))
    list_blobs = getattr(store, "list_blobs", None)
    if list_blobs is None:
        return []
    return sorted(str(n) for n in list_blobs() if str(n).startswith(prefix))


def _was_active(store: reg.RegistryStore, version: str) -> bool:
    suffix = f"_{version}.json"
    return any(name.endswith(suffix) for name in history_names(store))


def registry_status(store: reg.RegistryStore) -> dict[str, Any]:
    pointer, _ = read_active(store)
    latest = store.download_blob(reg.LATEST_CANDIDATE_BLOB)
    return {
        "active": None if pointer is None else pointer.model_dump(mode="json"),
        "active_version": reg.BASELINE_VERSION if pointer is None else pointer.version,
        "latest_candidate": None if latest is None else json.loads(latest),
        "rule_id": RULE_ID,
        "auto_promote": auto_promote_enabled(),
    }
