"""Walk-forward bake-off of candidate learners against the production configuration.

Every variant is evaluated on the SAME production feature frame (``features.json`` from a
pipeline run) with the SAME walk-forward folds and the SAME promotion gates. The output
is a machine-readable comparison; nothing here changes production. A variant may only be
adopted for a cell when it beats ``curated_ridge`` on the gate metrics recorded here.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.models.baseline import (
    REGRESSION_TARGETS,
    FoldSkip,
    walk_forward_regress_predict,
    walk_forward_train_predict,
)
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.models.learners import (
    CORE_CONTEXT_RIDGE,
    CURATED_RIDGE,
    PBP_AUGMENTED_RIDGE,
    REGRESSION_LEARNERS,
)
from gbsv_nfl.models.quality import (
    classification_quality_metrics,
    promote_classification_quality,
    regression_quality_metrics,
    strict_regression_promotion,
)
from gbsv_nfl.models.score_distribution import (
    SEGMENT_SCORE_COLUMNS,
    walk_forward_joint_score_predict,
)

ALL_TARGETS: tuple[str, ...] = (
    "home_win",
    "home_cover",
    "over",
    "home_win_1h",
    "home_cover_1h",
    "over_1h",
    "home_win_1q",
    "home_cover_1q",
    "over_1q",
    "away_team_total_1q",
    "home_team_total_1q",
    "away_team_total_1h",
    "home_team_total_1h",
    "away_team_total",
    "home_team_total",
)

PRODUCTION_VARIANT = f"independent:{CURATED_RIDGE}"

# Per-cell production variant. Change an entry ONLY with a bakeoff.json verdict showing the
# challenger passes the gate and strictly beats the previous variant (see ``_verdict``).
# A joint learner selected for one cell is a target-specific learner, not a claim that the
# persisted five-cell segment is jointly coherent. A full segment requires one invocation
# supplying all five cells before it may carry that coherence claim.
PRODUCTION_VARIANTS: dict[str, str] = {target: PRODUCTION_VARIANT for target in ALL_TARGETS}
# The 2026-10-04 1H/1Q joint-moneyline selections predate
# ``MODEL_INPUT_POLICY_VERSION``. They cannot validate a route after the point-in-time
# remediation changed its eligible input set and segment-market anchor semantics. Hold
# every target on the conservative curated path until a bake-off emitted under the current
# policy records a replacement decision. This is intentionally a configuration rollback,
# not evidence that the joint estimators are mathematically invalid.

CLASSIFICATION_LEARNERS: frozenset[str] = frozenset(
    {CURATED_RIDGE, CORE_CONTEXT_RIDGE, PBP_AUGMENTED_RIDGE}
)
BAKEOFF_LEARNERS: tuple[str, ...] = (CORE_CONTEXT_RIDGE, *REGRESSION_LEARNERS)


def predict_target_with_variant(
    df: pd.DataFrame,
    target: str,
    *,
    fold_skips: list[FoldSkip],
    variants: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Walk-forward predictions for ``target`` using its configured production variant."""
    variant = (variants or PRODUCTION_VARIANTS).get(target, PRODUCTION_VARIANT)
    family, _, learner = variant.partition(":")
    if family == "joint":
        segment = target.rsplit("_", 1)[1] if target.endswith(("_1h", "_1q")) else "fg"
        joint = walk_forward_joint_score_predict(
            df, segment, fold_skips=fold_skips, learner=learner
        )
        return joint[target]
    if family != "independent":
        raise ValueError(f"unknown variant family {family!r} for target {target!r}")
    # Resolve through the module at call time so test patches on ``baseline`` apply.
    from gbsv_nfl.models import baseline

    if target in REGRESSION_TARGETS:
        return baseline.walk_forward_regress_predict(
            df, target, fold_skips=fold_skips, learner=learner
        )
    if learner not in CLASSIFICATION_LEARNERS:
        raise ValueError(f"classification target {target!r} has one production learner")
    return baseline.walk_forward_train_predict(df, target, fold_skips=fold_skips, learner=learner)


def _hit_rate_vs_line(predictions: list[dict[str, Any]]) -> tuple[float | None, int]:
    """Share of priced predictions whose side matched the realised outcome vs the line."""
    hits = 0
    n = 0
    for row in predictions:
        side = row.get("side")
        line = row.get("line_used")
        outcome = row.get("outcome_actual")
        if side is None or line is None or not isinstance(outcome, (int, float)):
            continue
        kind = row.get("regression_kind")
        if kind == "spread":
            margin = float(outcome) + float(line)  # home margin + home handicap
            if margin == 0.0:
                continue
            won = (margin > 0.0) == (side == "home")
        else:
            diff = float(outcome) - float(line)
            if diff == 0.0:
                continue
            won = (diff > 0.0) == (side == "over")
        hits += int(won)
        n += 1
    return (hits / n if n else None), n


def _summarise(
    target: str, predictions: list[dict[str, Any]], skips: list[FoldSkip]
) -> dict[str, Any]:
    if target.startswith("home_win"):
        quality, blockers = promote_classification_quality(
            predictions, require_market_baseline=True
        )
        metrics = classification_quality_metrics(predictions)
        hit, hit_n = None, 0
    else:
        quality, blockers = strict_regression_promotion(predictions)
        metrics = regression_quality_metrics(predictions)
        hit, hit_n = _hit_rate_vs_line(predictions)
    return {
        "model_quality": quality,
        "quality_blockers": list(blockers),
        "metrics": metrics,
        "hit_rate_vs_line": hit,
        "hit_rate_n": hit_n,
        "prediction_count": len(predictions),
        "fold_skip_count": len(skips),
    }


def run_bakeoff(
    df: pd.DataFrame,
    *,
    learners: tuple[str, ...] = BAKEOFF_LEARNERS,
    include_joint: bool = True,
    targets: tuple[str, ...] = ALL_TARGETS,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Return ``{target: {variant: summary}}`` plus a per-target verdict block.

    Work units (one per variant x cell for the independent fits, one per variant x
    segment for the joint fits) are embarrassingly parallel: each re-runs the full
    walk-forward on the same frame with no shared state. They are distributed across a
    ``forkserver`` process pool so a 15-cell x 4-learner sweep uses every core instead of
    one. Pass ``max_workers=1`` to force the in-process sequential path (used by tests and
    for deterministic debugging).
    """
    results: dict[str, dict[str, Any]] = {t: {} for t in targets}

    indep_tasks: list[tuple[str, str]] = []
    for learner in learners:
        for target in targets:
            if (
                (target in REGRESSION_TARGETS and learner in REGRESSION_LEARNERS)
                or (target not in REGRESSION_TARGETS and learner in CLASSIFICATION_LEARNERS)
            ):
                indep_tasks.append((learner, target))
    joint_tasks: list[tuple[str, str]] = []
    if include_joint:
        joint_tasks = [
            (learner, segment)
            for learner in learners
            if learner in REGRESSION_LEARNERS
            for segment in SEGMENT_SCORE_COLUMNS
        ]

    total = len(indep_tasks) + len(joint_tasks)
    workers = _resolve_workers(max_workers, total)

    if workers == 1:
        _set_global_frame(df)
        done = 0
        for learner, target in indep_tasks:
            cell = _run_independent_unit(learner, target)
            done += 1
            if cell is not None:
                _store_cell(results, cell)
            _log_progress(done, total, f"independent:{learner}", target)
        for learner, segment in joint_tasks:
            cells = _run_joint_unit(learner, segment)
            done += 1
            for cell in cells:
                _store_cell(results, cell)
            _log_progress(done, total, f"joint:{learner}", segment)
    else:
        _run_parallel(df, indep_tasks, joint_tasks, results, workers, total)

    verdicts = {target: _verdict(target, variants) for target, variants in results.items()}
    return {
        "targets": results,
        "verdicts": verdicts,
        "production_variant": PRODUCTION_VARIANT,
        "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
    }


# --- parallel execution plumbing -------------------------------------------------------

_WORKER_FRAME: pd.DataFrame | None = None
_WORKER_TARGETS: frozenset[str] = frozenset(ALL_TARGETS)
_START_MONOTONIC = time.monotonic()


def _set_global_frame(df: pd.DataFrame) -> None:
    global _WORKER_FRAME
    _WORKER_FRAME = df


def _worker_frame() -> pd.DataFrame:
    if _WORKER_FRAME is None:
        raise RuntimeError("bake-off worker frame was not initialised before forking")
    return _WORKER_FRAME


def _worker_targets() -> frozenset[str]:
    return _WORKER_TARGETS


def _limit_worker_threads() -> None:
    """Pin each worker to one BLAS/OpenMP thread so N processes do not oversubscribe."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def _resolve_workers(max_workers: int | None, total: int) -> int:
    if total <= 1:
        return 1
    if max_workers is not None:
        return max(1, min(max_workers, total))
    return max(1, min(os.cpu_count() or 1, total))


def _run_independent_unit(learner: str, target: str) -> tuple[str, str, dict[str, Any]] | None:
    df = _worker_frame()
    skips: list[FoldSkip] = []
    if target in REGRESSION_TARGETS:
        preds = walk_forward_regress_predict(df, target, fold_skips=skips, learner=learner)
    elif learner in CLASSIFICATION_LEARNERS:
        preds = walk_forward_train_predict(df, target, fold_skips=skips, learner=learner)
    else:
        return None
    return (target, f"independent:{learner}", _summarise(target, preds, skips))


def _run_joint_unit(learner: str, segment: str) -> list[tuple[str, str, dict[str, Any]]]:
    df = _worker_frame()
    skips: list[FoldSkip] = []
    by_target = walk_forward_joint_score_predict(df, segment, fold_skips=skips, learner=learner)
    return [
        (target, f"joint:{learner}", _summarise(target, preds, skips))
        for target, preds in by_target.items()
        if target in _worker_targets()
    ]


def _store_cell(results: dict[str, dict[str, Any]], cell: tuple[str, str, dict[str, Any]]) -> None:
    target, variant, summary = cell
    if target in results:
        results[target][variant] = summary


def _log_progress(done: int, total: int, variant: str, label: str) -> None:
    elapsed = time.monotonic() - _START_MONOTONIC
    print(
        f"[bakeoff] {done:>3d}/{total} ({elapsed:6.0f}s) {variant} {label}",
        file=sys.stderr,
        flush=True,
    )


def _init_worker(frame: pd.DataFrame) -> None:
    _limit_worker_threads()
    _set_global_frame(frame)


def _indep_entry(args: tuple[str, str]) -> tuple[str, str, dict[str, Any]] | None:
    return _run_independent_unit(*args)


def _joint_entry(args: tuple[str, str]) -> list[tuple[str, str, dict[str, Any]]]:
    return _run_joint_unit(*args)


def _run_parallel(
    df: pd.DataFrame,
    indep_tasks: list[tuple[str, str]],
    joint_tasks: list[tuple[str, str]],
    results: dict[str, dict[str, Any]],
    workers: int,
    total: int,
) -> None:
    global _WORKER_TARGETS
    _WORKER_TARGETS = frozenset(results)
    _limit_worker_threads()
    # ``forkserver`` forks each worker from a clean, single-threaded server process. Plain
    # ``fork`` would inherit whatever locks the parent holds (coverage/pytest capture
    # threads under test, logging handlers in production) and deadlock the pool; the
    # feature frame is small enough that shipping it to workers via ``initargs`` is cheap.
    ctx = mp.get_context("forkserver")
    done = 0
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(df,)
    ) as pool:
        futures: dict[Future[Any], tuple[str, tuple[str, str]]] = {
            pool.submit(_indep_entry, task): ("independent", task) for task in indep_tasks
        }
        futures.update({pool.submit(_joint_entry, task): ("joint", task) for task in joint_tasks})
        for future in as_completed(futures):
            kind, (learner, label) = futures[future]
            payload = future.result()
            done += 1
            if kind == "independent":
                if isinstance(payload, tuple):
                    _store_cell(results, payload)
            else:
                for cell in payload:
                    _store_cell(results, cell)
            _log_progress(done, total, f"{kind}:{learner}", label)


def _primary_metric(target: str, summary: dict[str, Any]) -> float | None:
    metrics = summary["metrics"]
    key = "skill_vs_market" if target.startswith("home_win") else "skill_vs_training_mean"
    value = metrics.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _verdict(target: str, variants: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pick the best variant ONLY if it strictly beats production on the gate metric.

    A challenger must (a) pass the promotion gate, (b) beat production's primary skill
    metric, and (c) for regression, not degrade 1-sigma coverage outside the gate band.
    Otherwise production is retained. Ties go to production.
    """
    prod = variants.get(PRODUCTION_VARIANT)
    prod_skill = _primary_metric(target, prod) if prod else None
    best_name = PRODUCTION_VARIANT
    best_skill = prod_skill if prod_skill is not None else float("-inf")
    for name, summary in variants.items():
        if name == PRODUCTION_VARIANT or summary["quality_blockers"]:
            continue
        skill = _primary_metric(target, summary)
        if skill is None or skill <= best_skill:
            continue
        best_name, best_skill = name, skill
    return {
        "production_skill": prod_skill,
        "production_promoted": bool(prod and not prod["quality_blockers"]),
        "recommended_variant": best_name,
        "recommended_skill": best_skill if best_skill != float("-inf") else None,
        "changed": best_name != PRODUCTION_VARIANT,
    }


def load_feature_frame(pipeline_dir: Path) -> pd.DataFrame:
    path = pipeline_dir / "features.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_json(path)


def write_bakeoff(payload: dict[str, Any], out_path: Path) -> None:
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def render_table(payload: dict[str, Any]) -> str:
    lines = [
        f"{'target':22s} {'variant':28s} {'quality':38s} "
        f"{'skill':>8s} {'cov1s':>6s} {'hit':>6s} {'n':>5s}",
    ]
    for target, variants in payload["targets"].items():
        for name, summary in variants.items():
            m = summary["metrics"]
            skill = _primary_metric(target, summary)
            cov = m.get("coverage_1sigma")
            hit = summary.get("hit_rate_vs_line")
            lines.append(
                f"{target:22s} {name:28s} {summary['model_quality']:38s} "
                f"{(f'{skill:+.4f}' if skill is not None else '-'):>8s} "
                f"{(f'{cov:.3f}' if isinstance(cov, float) else '-'):>6s} "
                f"{(f'{hit:.3f}' if isinstance(hit, float) else '-'):>6s} "
                f"{summary.get('hit_rate_n') or m.get('labeled_rows') or 0:>5d}"
            )
        v = payload["verdicts"][target]
        lines.append(
            f"  -> {'CHANGE' if v['changed'] else 'keep'}: {v['recommended_variant']}"
            f" (prod skill {v['production_skill']}, best {v['recommended_skill']})"
        )
    return "\n".join(lines)
