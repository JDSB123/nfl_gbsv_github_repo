"""Reproducible refit of the ``stats_qb_adjust`` linear stacks (MARGIN_STACK / TOTAL_STACK).

Production applies an affine QB-value adjustment to the joint model's base projection:

    margin = i_m + b_m * stacked + c_m * qb_value_diff
    total  = i_t + b_t * v3_total + c_t * qb_value_sum + d_t * backup_sum

Documented protocol (``stats_qb_adjust``): QB value, half-lives, replacement level, shrinkage and
the backup rule tuned on walk-forward folds 2018-2022 (54 configs, forward selection), final
linear stack fit 2015-2022 by least squares, tested once on 2023-2025. The original fitter was
never in the repo.

This module refits the linear stacks by ordinary least squares from the per-game table that
``scripts/research/score_gap/backtest_joint.py`` writes, which records each game's base
projection (``stacked``, ``v3_total``) and QB inputs (``qbadj_*``) as production computed them on
data strictly before the game. The QB-value hyperparameters are not re-searched: the replay
records only the production configuration's values.

Two fits:

* ``committed_base``: fit on train seasons using the replayed committed base projections. Those
  bases are in-sample for the committed joint coefficients (fit 2016-2022), as in the original
  research setup; this is the reproduction check.
* ``oof_base`` (optional): fit on out-of-fold bases from ``joint_refit.refit`` (nested
  walk-forward stacked margin 2019-22, out-of-fold v3 total 2018-22) and scored on 2023-25 with the
  refit joint base, so no base projection in the fit is in-sample.

Closing lines are joined only to report the market's own error; they are never inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models import stats_qb_adjust

MARGIN_INPUTS: dict[str, str] = {"margin": "stacked", "qb_diff": "qbadj_qb_value_diff"}
TOTAL_INPUTS: dict[str, str] = {
    "total": "v3_total",
    "qb_sum": "qbadj_qb_value_sum",
    "backup_sum": "qbadj_backup_sum",
}


@dataclass(frozen=True)
class QbAdjustConfig:
    train_seasons: tuple[int, ...] = tuple(range(2016, 2023))
    test_seasons: tuple[int, ...] = (2023, 2024, 2025)

    def __post_init__(self) -> None:
        if set(self.train_seasons) & set(self.test_seasons):
            raise ValueError("train and test seasons overlap")
        if max(self.train_seasons) >= min(self.test_seasons):
            raise ValueError("test seasons must come after every train season")


def fit_ols(frame: pd.DataFrame, inputs: Mapping[str, str], target: str) -> dict[str, float]:
    """Least squares with an intercept; returns the ``stats_qb_adjust`` stack layout."""
    x = frame.loc[:, list(inputs.values())].to_numpy(dtype=float)
    y = frame[target].to_numpy(dtype=float)
    if len(y) <= x.shape[1] + 1:
        raise ValueError("too few rows for the stack fit")
    design = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return {"intercept": float(beta[0])} | {
        name: float(b) for name, b in zip(inputs, beta[1:], strict=True)
    }


def apply(stack: Mapping[str, float], frame: pd.DataFrame, inputs: Mapping[str, str]) -> Any:
    out = np.full(len(frame), float(stack["intercept"]))
    for name, col in inputs.items():
        out = out + float(stack[name]) * frame[col].to_numpy(dtype=float)
    return out


def _require(frame: pd.DataFrame) -> None:
    need = {
        "season",
        "result",
        "total",
        "spread_line",
        "total_line",
        "qbadj_margin",
        "qbadj_total",
        *MARGIN_INPUTS.values(),
        *TOTAL_INPUTS.values(),
    }
    missing = sorted(need - set(frame.columns))
    if missing:
        raise ValueError(f"feature table is missing columns: {missing}")
    if frame["result"].isna().any():
        raise ValueError("feature table has games without a final result")


def _mae(pred: Any, actual: Any) -> float:
    return round(float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(actual, float)))), 4)


def _close_mae(line: Any, actual: Any) -> tuple[float | None, int]:
    """Closing-line MAE over the games that have a close (None if none), and that count.

    Only the market benchmark is restricted; model MAEs keep every test game.
    """
    q = np.asarray(line, dtype=float)
    y = np.asarray(actual, dtype=float)
    have = ~np.isnan(q)
    if not have.any():
        return None, 0
    return _mae(q[have], y[have]), int(have.sum())


def committed_matches_replay(frame: pd.DataFrame) -> dict[str, float]:
    """Max |committed stack applied to the replay inputs - the replay's served value| (the replay
    rounds served values to 0.001 / 0.01)."""
    m = apply(stats_qb_adjust.MARGIN_STACK, frame, MARGIN_INPUTS)
    t = apply(stats_qb_adjust.TOTAL_STACK, frame, TOTAL_INPUTS)
    return {
        "margin": round(float(np.max(np.abs(m - frame["qbadj_margin"]))), 4),
        "total": round(float(np.max(np.abs(t - frame["qbadj_total"]))), 4),
    }


def evaluate(
    test: pd.DataFrame,
    margin_base: str,
    total_base: str,
    stacks: Mapping[str, tuple[Mapping[str, float], Mapping[str, float]]],
) -> dict[str, Any]:
    """Margin / total MAE of the base, each (margin, total) stack, and the closing line."""
    m_inputs = {"margin": margin_base, "qb_diff": MARGIN_INPUTS["qb_diff"]}
    t_inputs = {"total": total_base} | {k: v for k, v in TOTAL_INPUTS.items() if k != "total"}
    preds_m = {"base": test[margin_base].to_numpy(dtype=float)}
    preds_t = {"base": test[total_base].to_numpy(dtype=float)}
    for name, (ms, ts) in stacks.items():
        preds_m[name] = apply(ms, test, m_inputs)
        preds_t[name] = apply(ts, test, t_inputs)
    margin: dict[str, float | None] = {k: _mae(v, test["result"]) for k, v in preds_m.items()}
    total: dict[str, float | None] = {k: _mae(v, test["total"]) for k, v in preds_t.items()}
    close_m, n_close_m = _close_mae(test["spread_line"], test["result"])
    close_t, n_close_t = _close_mae(test["total_line"], test["total"])
    margin["close"], total["close"] = close_m, close_t
    return {
        "n_games": len(test),
        "margin_mae": margin,
        "total_mae": total,
        "close_n_games": {"margin": n_close_m, "total": n_close_t},
        "paired_mae_diff_vs_base": {
            "margin": _paired(preds_m, test["result"]),
            "total": _paired(preds_t, test["total"]),
        },
    }


def _paired(preds: Mapping[str, Any], actual: Any) -> dict[str, dict[str, float]]:
    """MAE(candidate) - MAE(base) with its paired standard error, per candidate."""
    y = np.asarray(actual, dtype=float)
    base = np.abs(np.asarray(preds["base"], dtype=float) - y)
    out: dict[str, dict[str, float]] = {}
    for name, p in preds.items():
        if name == "base":
            continue
        d = np.abs(np.asarray(p, dtype=float) - y) - base
        out[name] = {
            "diff": round(float(np.mean(d)), 4),
            "se": round(float(np.std(d, ddof=1) / np.sqrt(len(d))), 4),
        }
    return out


def committed() -> tuple[dict[str, float], dict[str, float]]:
    return dict(stats_qb_adjust.MARGIN_STACK), dict(stats_qb_adjust.TOTAL_STACK)


def refit(
    frame: pd.DataFrame,
    config: QbAdjustConfig | None = None,
    *,
    oof: pd.DataFrame | None = None,
    test_refit_base: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Fit the stacks on train seasons; score the test seasons once.

    ``oof``: train-season rows with ``oof_margin`` / ``oof_total`` out-of-fold base projections
    (and the ``qbadj_*`` inputs, result, total). ``test_refit_base``: test rows with
    ``refit_margin`` / ``refit_total`` (the refit joint base) for scoring the ``oof_base`` fit.
    """
    config = config or QbAdjustConfig()
    _require(frame)
    train = frame[frame["season"].isin(config.train_seasons)]
    test = frame[frame["season"].isin(config.test_seasons)]
    if train.empty or test.empty:
        raise ValueError("train or test seasons have no games")
    margin = fit_ols(train, MARGIN_INPUTS, "result")
    total = fit_ols(train, TOTAL_INPUTS, "total")
    out: dict[str, Any] = {
        "committed_base": {
            "margin_stack": margin,
            "total_stack": total,
            "n_train_games": len(train),
            "train_seasons": sorted(int(s) for s in train["season"].unique()),
        },
        "committed_replay_parity": committed_matches_replay(frame),
        "test_committed_base": evaluate(
            test,
            "stacked",
            "v3_total",
            {"committed_stack": committed(), "refit_stack": (margin, total)},
        ),
    }
    if oof is not None and test_refit_base is not None:
        if set(oof["season"]) & set(config.test_seasons):
            raise ValueError("out-of-fold rows include test seasons")
        m_rows = oof[oof["oof_margin"].notna()]
        t_rows = oof[oof["oof_total"].notna()]
        oof_margin = fit_ols(
            m_rows, {"margin": "oof_margin", "qb_diff": "qbadj_qb_value_diff"}, "result"
        )
        oof_total = fit_ols(
            t_rows,
            {"total": "oof_total"} | {k: v for k, v in TOTAL_INPUTS.items() if k != "total"},
            "total",
        )
        out["oof_base"] = {
            "margin_stack": oof_margin,
            "total_stack": oof_total,
            "n_margin_games": len(m_rows),
            "margin_seasons": sorted(int(s) for s in m_rows["season"].unique()),
            "n_total_games": len(t_rows),
            "total_seasons": sorted(int(s) for s in t_rows["season"].unique()),
        }
        out["test_refit_base"] = evaluate(
            test_refit_base,
            "refit_margin",
            "refit_total",
            {
                "committed_stack": committed(),
                "refit_stack_committed_base": (margin, total),
                "refit_stack_oof_base": (oof_margin, oof_total),
            },
        )
    return out


def rounded(stack: Mapping[str, float], digits: int = 6) -> dict[str, float]:
    return {k: round(v, digits) for k, v in stack.items()}
