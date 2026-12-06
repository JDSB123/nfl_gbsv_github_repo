"""Evidence-driven fire status per segment x market (pre-registered rule, never manual).

``FIRE_STATUS_RULE`` (mirrored in ``fire_status_rule.json``; a test pins the two equal) was
committed before any live evaluation with it. For each of the 15 segment x market cells:

* **Evidence**: settled fires (canonical ``fire_ratings`` rating >= ``min_fire_rating``) whose
  ledger entry has a comparable same-book, same-line probability CLV (``same_book_two_sided_v2``),
  signed to the fire's side; current and previous season (rolling window).
* **CI**: 95% percentile bootstrap of the mean CLV, resampling whole (season, week) clusters
  (games in a week share market moves), seeded, so a rerun gives the same interval.
* ``FIRE_VALIDATED`` iff ``n >= min_settled`` and ``ci_low > 0`` **and** the latest rolling
  holdout evidence for the market says ``SUPPORTS``; markets without holdout evidence cannot be
  validated.
* ``FIRE_SUSPENDED`` iff ``n >= min_settled`` and ``ci_high < 0`` (live CLV entirely below 0):
  ratings are hidden on the board with the reason, never re-labelled.
* Otherwise ``FIRE_LIVE`` (owner decision 2026-12-05, ``tracking.live_mode``): fires are
  served as live picks (rating >= 2, moneyline >= 3 per the owner's 2026-12-06 decision;
  1 unit paper stake). With the kill switch
  (``GBSV_NFL_FIRES_LIVE=false``) this is ``FIRE_RESEARCH`` again (labelled research, PASS).

The status never changes a rating unless SUSPENDED (which also pulls the market's live picks).
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.markets import MARKETS, SEGMENTS

RULE_ID = "fire_status_rule_v1_2026_11_29"
VALIDATED = "FIRE_VALIDATED"
RESEARCH = "FIRE_RESEARCH"
LIVE = "FIRE_LIVE"
SUSPENDED = "FIRE_SUSPENDED"
STATUSES = frozenset({VALIDATED, RESEARCH, LIVE, SUSPENDED})
SUPPORTS = "SUPPORTS"
STATUS_BLOB = "models/health/fire_status.json"
RULE_JSON = Path(__file__).with_name("fire_status_rule.json")
SUSPENDED_REASON = "FIRE_SUSPENDED_LIVE_CLV_BELOW_ZERO"

FIRE_STATUS_RULE: dict[str, Any] = {
    "id": RULE_ID,
    "adr": "docs/decisions/ADR_MODEL_LIFECYCLE.md",
    "committed_before_first_live_evaluation": True,
    "min_fire_rating": 2,
    "min_settled": 100,
    "confidence": 0.95,
    "bootstrap": {"samples": 2000, "seed": 20261129, "cluster": "(season, week)"},
    "window": "current season and the previous season",
    "evidence": "ledger frozen first entry per game x segment x market (dedupe_game_market), "
    "clv_probability (same_book_two_sided_v2) signed to the side of the fire rating the board "
    "published with that entry; settled = kickoff <= as_of and comparable CLV",
    "holdout_evidence": "market_evidence.active[cell].verdict of the newest refit evaluation "
    "made against the active coefficient version (refit_job.MARKET_EVIDENCE_RULE: FG spread, "
    "total and moneyline only); other cells have none and cannot be validated",
    "validated": "n >= min_settled and ci_low > 0 and holdout evidence == SUPPORTS",
    "suspended": "n >= min_settled and ci_high < 0",
    "research": "otherwise",
    "staking": "unchanged (PASS); the status is a label, SUSPENDED also hides the rating",
    "live_owner_amendment": {
        "decision": "owner_live_fires_2026_12_05",
        "status": "FIRE_LIVE replaces FIRE_RESEARCH (the 'otherwise' case); VALIDATED and "
        "SUSPENDED are unchanged",
        "staking": "a fire rated >= min_fire_rating on a market withheld only for model "
        "validation is an official live pick, 1 unit paper stake; SUSPENDED hides it",
        "kill_switch": "GBSV_NFL_FIRES_LIVE=false restores FIRE_RESEARCH and PASS",
        "min_live_rating": {
            "decision": "owner_moneyline_fire3_2026_12_06",
            "default": 2,
            "by_market": {"moneyline": 3},
            "note": "the rating a live pick needs; min_fire_rating (evidence) is unchanged",
        },
    },
}

CELLS: tuple[str, ...] = tuple(f"{s.value}/{m.value}" for s in SEGMENTS for m in MARKETS)


def committed_rule_json() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(RULE_JSON.read_text(encoding="utf-8"))
    return loaded


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Hashable],
    *,
    samples: int,
    seed: int,
    confidence: float,
) -> tuple[float, float] | None:
    """Percentile CI of the mean, resampling whole clusters (None with < 2 clusters)."""
    if len(values) != len(clusters):
        raise ValueError("one cluster label per value")
    groups: dict[Hashable, list[float]] = {}
    for v, c in zip(values, clusters, strict=True):
        groups.setdefault(c, []).append(float(v))
    keys = sorted(groups, key=repr)
    if len(keys) < 2 or samples <= 0:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for key in rng.choices(keys, k=len(keys)):
            total += sum(groups[key])
            count += len(groups[key])
        means.append(total / count)
    means.sort()
    alpha = 1.0 - confidence
    return means[math.floor((alpha / 2) * (samples - 1))], means[
        math.ceil((1 - alpha / 2) * (samples - 1))
    ]


def decide(
    clv: Sequence[float],
    clusters: Sequence[Hashable],
    *,
    holdout: str | None,
    rule: Mapping[str, Any] = FIRE_STATUS_RULE,
) -> dict[str, Any]:
    """The pre-registered decision for one cell (full precision; nothing rounded first)."""
    n = len(clv)
    boot = rule["bootstrap"]
    ci = cluster_bootstrap_ci(
        clv,
        clusters,
        samples=int(boot["samples"]),
        seed=int(boot["seed"]),
        confidence=float(rule["confidence"]),
    )
    enough = n >= int(rule["min_settled"])
    status, reason = _otherwise(), "fewer than min_settled settled fires" if not enough else None
    if enough and ci is None:
        reason = "no cluster CI (fewer than two weeks)"
    elif enough and ci is not None:
        low, high = ci
        if high < 0:
            status, reason = SUSPENDED, SUSPENDED_REASON
        elif low > 0 and holdout == SUPPORTS:
            status, reason = VALIDATED, None
        elif low > 0:
            reason = "live CLV CI above 0 but no supporting rolling-holdout evidence"
        else:
            reason = "live CLV CI includes 0"
    return {
        "status": status,
        "reason": reason,
        "n_settled_fires": n,
        "n_weeks": len(set(clusters)),
        "mean_clv_probability": statistics.fmean(clv) if n else None,
        "ci_low": None if ci is None else ci[0],
        "ci_high": None if ci is None else ci[1],
        "holdout_evidence": holdout,
        "rule_id": rule["id"],
    }


def _otherwise() -> str:
    """The status without decisive evidence: FIRE_LIVE (owner decision) unless killed."""
    from gbsv_nfl.tracking import live_mode

    return LIVE if live_mode.enabled() else RESEARCH


def default_statuses(source: str = "NO_HEALTH_REPORT") -> dict[str, Any]:
    """Every cell FIRE_LIVE (or FIRE_RESEARCH with the kill switch): what is served without
    evidence."""
    status = _otherwise()
    return {
        "rule_id": RULE_ID,
        "source": source,
        "cells": {
            cell: {"status": status, "reason": "no live evidence evaluated yet"} for cell in CELLS
        },
    }


def load_statuses(store: Any) -> dict[str, Any]:
    """The latest published statuses (``models/health/fire_status.json``) or the default."""
    if store is None:
        return default_statuses("blob persistence not configured")
    try:
        raw = store.download_blob(STATUS_BLOB)
    except Exception as error:  # never break the board
        return default_statuses(f"fire status unreadable: {type(error).__name__}")
    if raw is None:
        return default_statuses()
    try:
        body = json.loads(raw)
        cells = body["cells"]
        if body.get("rule_id") != RULE_ID or set(cells) != set(CELLS):
            return default_statuses("fire status file does not match the rule")
        for cell in cells.values():
            if cell.get("status") not in STATUSES:
                return default_statuses("fire status file has an unknown status")
    except (ValueError, KeyError, TypeError, AttributeError):
        return default_statuses("fire status file invalid")
    return {
        "rule_id": RULE_ID,
        "source": "models/health/fire_status.json",
        "generated_at_utc": body.get("generated_at_utc"),
        # A file written before (or after) the live decision is read in the current mode:
        # its research/live "otherwise" status follows the switch; evidence statuses stand.
        "cells": {
            c: {
                "status": _otherwise() if v["status"] in (RESEARCH, LIVE) else v["status"],
                "reason": v.get("reason"),
            }
            for c, v in cells.items()
        },
    }


def _apply_row(row: dict[str, Any], segment: str, statuses: Mapping[str, Any]) -> None:
    ratings = row.get("fire_ratings")
    if not isinstance(ratings, dict):
        return
    for market, block in ratings.items():
        if not isinstance(block, dict):
            continue
        cell = statuses["cells"].get(f"{segment}/{market}") or {}
        status = cell.get("status", _otherwise())
        block["fire_status"] = status
        block["fire_status_reason"] = cell.get("reason")
        if status == SUSPENDED and block.get("rating") is not None:
            block["suspended_rating"] = block["rating"]
            block["rating"] = None
            block["reason"] = SUSPENDED_REASON
            block["label"] = "Hidden: fires in this market lose to the closing line (live CLV)"


def apply_to_preview(preview: dict[str, Any], statuses: Mapping[str, Any]) -> None:
    """Annotate ``fire_ratings`` of the FG preview and each 1H/1Q row (in place)."""
    if not isinstance(preview, dict):
        return
    _apply_row(preview, "FG", statuses)
    for seg, row in (preview.get("segments") or {}).items():
        if isinstance(row, dict):
            _apply_row(row, str(seg).upper(), statuses)


def board_block(statuses: Mapping[str, Any]) -> dict[str, Any]:
    """Top-level board / card block: one status per segment x market."""
    return {
        "rule_id": statuses.get("rule_id", RULE_ID),
        "source": statuses.get("source"),
        "generated_at_utc": statuses.get("generated_at_utc"),
        "staking_effect": (
            "live picks: fires rated >= 2 (moneyline >= 3) are official picks, "
            "1 unit paper stake; "
            "FIRE_SUSPENDED markets are pulled"
            if _otherwise() == LIVE
            else "none (staking stays PASS)"
        ),
        "cells": {c: dict(v) for c, v in statuses["cells"].items()},
    }
