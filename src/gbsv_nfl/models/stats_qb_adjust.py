"""QB value + backup-QB adjustment on top of the joint stats model (no market inputs).

Research: /workspace/qbinj (feats.py, evalq.py, fitprod.py). Pre-game starter QB value =
recency-weighted (halflife ``H`` of that QB's own games) EPA per dropback, shrunk toward a
replacement level ``R`` with ``K`` pseudo-dropbacks. Backup flag: the starter is not the team's
most frequent starter over its last 8 completed games and has fewer than 8 known starts.

Tuned on expanding walk-forward folds 2018-2022 (54 configs); kept by forward selection with a
CV MAE gain >= 0.01 pts. Final linear stack fit 2015-2022; tested once on 2023-2025:
margin MAE 10.125 -> 10.088, totals MAE 10.385 -> 10.330 (closing line 9.786 / 10.120).
Betting gate failed (ATS 49.2%, O/U 50.7%, CLV < 0), so staking is unchanged; accuracy only.
Those historical fit metrics predate the QB identity correction and must be revalidated.

2026-11-29: revalidated on point-in-time inputs by a pre-registered rule
(docs/decisions/ADR_MODEL_FIXES_ROUND2.md). The documented gains do not reproduce and neither
stack beats the bare base projection out of fold, so both stacks are now the identity. The QB
inputs are still computed and published with weight 0; rollback values are kept below.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from gbsv_nfl.models.qb_identity import QbIdentityIndex
from gbsv_nfl.models.stats_joint import _t

QB_ADJUST_ID = "qb_value_v1"
REPLACEMENT_EPA = -0.05
SHRINK_DROPBACKS = 50.0
MARGIN_HALFLIFE, TOTAL_HALFLIFE = 16.0, 4.0
BACKUP_WINDOW, BACKUP_MAX_STARTS = 8, 8
# Stacks dropped (2026-11-29, docs/decisions/ADR_MODEL_FIXES_ROUND2.md, rule ``qb_stack`` of
# model_fixes_round2_v1_2026_11_29). On walk-forward out-of-fold training rows (point-in-time
# pregame replay) neither the committed stack nor an out-of-fold refit beat the bare base
# projection by more than 1.96 SE (margin: committed -0.014 +/- 0.032 MAE; total: committed
# -0.029 +/- 0.055), so production serves the joint model's stacked margin and v3 total as they
# are. The QB value inputs are still computed and published (``qb_adjust`` block), weight 0.
# One-time 2023-25 test (855 games, MAE): margin 10.152 (drop) vs 10.187 (committed); total
# 10.364 (drop) vs 10.342 (committed), +0.022 +/- 0.055.
# Evidence: docs/evaluation/model_fixes_2026-11-29/qb_adjust/results.json.
# Rollback (served until 2026-11-29):
#   MARGIN_STACK = {"intercept": 0.644964, "margin": 0.954268, "qb_diff": 6.230461}
#   TOTAL_STACK = {"intercept": 26.882434, "total": 0.406899, "qb_sum": 9.836012,
#                  "backup_sum": -2.159153}
MARGIN_STACK = {"intercept": 0.0, "margin": 1.0, "qb_diff": 0.0}
TOTAL_STACK = {"intercept": 0.0, "total": 1.0, "qb_sum": 0.0, "backup_sum": 0.0}
STACK_RULE = "model_fixes_round2_v1_2026_11_29"
STACK_STATUS = "STACK_DROPPED_NO_OUT_OF_FOLD_EVIDENCE"


def qb_value_fn(
    qb_eff: Iterable[Any],
    wi: Mapping[tuple[int, int], int],
    now: int,
    halflife: float,
    *,
    identity: QbIdentityIndex | None = None,
) -> Any:
    """name -> shrunk recency-weighted EPA/dropback using QB-games strictly before ``now``."""
    decay = 0.5 ** (1.0 / halflife)
    games: dict[str, list[tuple[int, float, float]]] = {}
    prior = [q for q in qb_eff if (q.season, q.week) in wi and wi[(q.season, q.week)] < now]
    identity = identity or QbIdentityIndex((q.passer, getattr(q, "passer_id", None)) for q in prior)
    for q in prior:
        idx = wi.get((q.season, q.week))
        if idx is None or idx >= now or not q.dropbacks:
            continue
        key = identity.resolve(q.passer, getattr(q, "passer_id", None))
        if key is not None:
            games.setdefault(key, []).append((idx, float(q.qb_epa_sum), float(q.dropbacks)))
    state: dict[str, tuple[float, float]] = {}
    for key, rows in games.items():
        se = sn = 0.0
        for _, e, n in sorted(rows):
            se, sn = se * decay + e, sn * decay + n
        state[key] = (se, sn)

    def value(name: str | None, player_id: str | None = None) -> float:
        key = identity.resolve(name, player_id)
        se, sn = state.get(key, (0.0, 0.0)) if key is not None else (0.0, 0.0)
        return (se + SHRINK_DROPBACKS * REPLACEMENT_EPA) / (sn + SHRINK_DROPBACKS)

    return value


def backup_fn(history: Sequence[Any], *, identity: QbIdentityIndex | None = None) -> Any:
    """(team, starter) -> 1.0 if a non-primary starter with < 8 known starts."""
    recent: dict[str, list[str]] = {}
    starts: Counter[str] = Counter()
    identity = identity or QbIdentityIndex(
        (getattr(g, f"{side}_qb", None), getattr(g, f"{side}_qb_id", None))
        for g in history
        if g.completed
        for side in ("home", "away")
    )
    for g in history:
        if not g.completed:
            continue
        for side in ("home", "away"):
            team, qb = _t(getattr(g, side)), getattr(g, f"{side}_qb")
            key = identity.resolve(qb, getattr(g, f"{side}_qb_id", None))
            if key is not None:
                recent.setdefault(team, []).append(key)
                starts[key] += 1

    def flag(team: str, qb: str | None, player_id: str | None = None) -> float:
        rec = recent.get(_t(team), [])[-BACKUP_WINDOW:]
        key = identity.resolve(qb, player_id)
        if key is None or not rec:
            return 0.0
        primary = Counter(rec).most_common(1)[0][0]
        return float(key != primary and starts[key] < BACKUP_MAX_STARTS)

    return flag


def adjust(
    margin: float,
    total: float,
    *,
    qb_margin: tuple[float, float],
    qb_total: tuple[float, float],
    backup: tuple[float, float],
) -> tuple[float, float, dict[str, float]]:
    qb_diff = qb_margin[0] - qb_margin[1]
    qb_sum = qb_total[0] + qb_total[1]
    backup_sum = backup[0] + backup[1]
    m = MARGIN_STACK
    t = TOTAL_STACK
    new_margin = m["intercept"] + m["margin"] * margin + m["qb_diff"] * qb_diff
    new_total = (
        t["intercept"] + t["total"] * total + t["qb_sum"] * qb_sum + t["backup_sum"] * backup_sum
    )
    feats = {"qb_value_diff": qb_diff, "qb_value_sum": qb_sum, "backup_sum": backup_sum}
    return new_margin, new_total, feats
