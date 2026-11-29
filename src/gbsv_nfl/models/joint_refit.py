"""Reproducible refit of the ``stats_joint_v1`` coefficients (Stack A, the live board model).

The committed coefficients (``stats_joint_coefs`` ENET / STACK / TOTAL_V3 / CAL_*, and
``stats_ensemble.STACK_MARGIN_AVAIL`` = v4) came from a research fitter that was never in this
repo. This module refits them from the per-game feature table that
``scripts/research/score_gap/backtest_joint.py`` writes (production ``predict`` replayed week by
week on data strictly before each week), with the documented protocol:

* v4 margin: ridge alpha=100 on its 9 inputs.
* elastic-net margin: alpha=1, l1_ratio=0.5, over every joint feature the production path emits.
* Both, and every other penalized fit here, put the penalty on z-scored inputs (population sd)
  and report coefficients on the raw input scale (see ``_standardized_fit``).
* stack: ridge alpha=1 on walk-forward out-of-fold [elastic net, v4]. Folds are expanding: the
  fold for season Y is fit on train seasons < Y only.
* v3 total: ridge alpha=100 on the 12 TOTAL_V3 inputs.
* calibration: slope-only Platt ``p = sigmoid(a * edge / sd)`` on out-of-sample edges (served
  projection minus the closing line), pushes excluded, the same fixed ``sd`` as production.
  The served projection applies the production QB-value adjustment (``stats_qb_adjust``,
  affine in the base projection) to each refit base. Cover edges use a nested walk-forward
  stack (the stack for fold Y is fit on out-of-fold rows of folds < Y), so the first fold
  contributes no cover-calibration rows.

Closing lines (``spread_line`` / ``total_line``) are used ONLY for calibration and evaluation,
never as model inputs. The final fit uses train seasons only; test seasons are scored once.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge  # type: ignore[import-untyped]

from gbsv_nfl.models import stats_ensemble, stats_joint_coefs, stats_qb_adjust

# v4 input -> backtest column (the v4 formula in stats_ensemble.predict).
V4_INPUTS: dict[str, str] = {
    "elo": "elo_c",
    "massey": "massey_c",
    "offdef": "od_m_c",
    "poisson": "po_m_c",
    "epa": "f_epa_m",
    "sr": "f_sr_m",
    "qb_epa": "f_qb_epa_d",
    "injury": "f_inj_d",
    "continuity": "f_cont_d",
}
TOTAL_INPUTS: tuple[str, ...] = tuple(k for k in stats_joint_coefs.TOTAL_V3 if k != "intercept")
GAME_TYPES: tuple[str, ...] = ("REG", "WC", "DIV", "CON", "SB")
OUTCOME_COLUMNS: tuple[str, ...] = (
    "home_score",
    "away_score",
    "result",
    "total",
    "spread_line",
    "total_line",
)


@dataclass(frozen=True)
class RefitConfig:
    train_seasons: tuple[int, ...] = tuple(range(2016, 2023))
    fold_seasons: tuple[int, ...] = tuple(range(2018, 2023))
    test_seasons: tuple[int, ...] = (2023, 2024, 2025)
    enet_alpha: float = 1.0
    enet_l1_ratio: float = 0.5
    v4_alpha: float = 100.0
    stack_alpha: float = 1.0
    total_alpha: float = 100.0
    cover_sd: float = float(stats_joint_coefs.CAL_COVER["sd"])
    over_sd: float = float(stats_joint_coefs.CAL_OVER["sd"])

    def __post_init__(self) -> None:
        train, folds, test = set(self.train_seasons), set(self.fold_seasons), set(self.test_seasons)
        if len(self.fold_seasons) < 2 or list(self.fold_seasons) != sorted(folds):
            raise ValueError("need at least two distinct, ascending fold seasons")
        if not folds <= train:
            raise ValueError("fold seasons must be train seasons")
        if train & test:
            raise ValueError("train and test seasons overlap")
        if min(self.fold_seasons) <= min(self.train_seasons):
            raise ValueError("the first fold needs at least one earlier train season")
        if max(train) >= min(test):
            raise ValueError("test seasons must come after every train season")


@dataclass(frozen=True)
class LinearFit:
    intercept: float
    coefs: dict[str, float]

    def predict(self, frame: pd.DataFrame, columns: Mapping[str, str]) -> np.ndarray[Any, Any]:
        out = np.full(len(frame), self.intercept, dtype=float)
        for name, value in self.coefs.items():
            out += value * frame[columns[name]].to_numpy(dtype=float)
        return out

    def as_dict(self, digits: int = 6) -> dict[str, float]:
        return {"intercept": round(self.intercept, digits)} | {
            k: round(v, digits) for k, v in self.coefs.items()
        }


@dataclass
class RefitResult:
    config: RefitConfig
    enet_features: tuple[str, ...]
    v4: LinearFit
    enet: LinearFit
    stack: LinearFit
    total: LinearFit
    cal_cover_a: float
    cal_over_a: float
    oof: pd.DataFrame
    test: pd.DataFrame
    n_train: int
    metrics: dict[str, Any] = field(default_factory=dict)


def enet_feature_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    """Every joint feature the production path emitted (``f_<name>`` columns), sorted."""
    return tuple(sorted(c[2:] for c in frame.columns if c.startswith("f_")))


def attach_outcomes(features: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Join final scores and closing lines (nflverse games.csv) on ``game_id``.

    The lines are joined for calibration/evaluation only; the fitter never uses them as inputs.
    """
    missing = [c for c in ("game_id", *OUTCOME_COLUMNS) if c not in games.columns]
    if missing:
        raise ValueError(f"games table is missing columns: {missing}")
    for name, table in (("games", games), ("feature", features)):
        dup = table["game_id"][table["game_id"].duplicated()]
        if not dup.empty:
            raise ValueError(f"{name} table repeats game_id: {sorted(set(dup))[:5]}")
    keep = games.loc[:, ["game_id", *OUTCOME_COLUMNS]]
    merged = features.merge(keep, on="game_id", how="left", validate="one_to_one", indicator=True)
    unmatched = merged.loc[merged["_merge"] != "both", "game_id"]
    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} replay games are not in the games table: {sorted(unmatched)[:5]}"
        )
    return merged.drop(columns="_merge")


def validate_coverage(
    features: pd.DataFrame, games: pd.DataFrame, seasons: Sequence[int]
) -> dict[int, int]:
    """Every completed game of each season must be in the replay, and nothing else.

    Rejects partial or stale replay tables instead of silently fitting fewer games.
    Returns games per season.
    """
    done = games[games["game_type"].isin(GAME_TYPES) & games["result"].notna()]
    counts: dict[int, int] = {}
    for season in seasons:
        want = set(done.loc[done["season"] == season, "game_id"])
        have = set(features.loc[features["season"] == season, "game_id"])
        if want != have:
            raise ValueError(
                f"season {season}: replay covers {len(have)} games, schedule has {len(want)} "
                f"completed (missing {sorted(want - have)[:3]}, extra {sorted(have - want)[:3]})"
            )
        counts[int(season)] = len(have)
    return counts


def _xy(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray[Any, Any]:
    return np.asarray(frame.loc[:, list(columns)].to_numpy(dtype=float), dtype=float)


def _standardized_fit(
    model: Any, x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], names: Sequence[str]
) -> LinearFit:
    """Fit on z-scored inputs (population sd; constant columns get sd=1, so a zero
    coefficient), then express the coefficients on the raw input scale."""
    mean = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    model.fit((x - mean) / sd, y)
    raw = np.asarray(model.coef_, dtype=float) / sd
    intercept = float(model.intercept_) - float(np.dot(raw, mean))
    return LinearFit(intercept, {k: float(c) for k, c in zip(names, raw, strict=True)})


def fit_ridge(
    frame: pd.DataFrame, columns: Mapping[str, str], target: str, alpha: float
) -> LinearFit:
    """Ridge with the penalty on standardized inputs, raw-scale coefficients."""
    x = _xy(frame, list(columns.values()))
    return _standardized_fit(
        Ridge(alpha=alpha), x, frame[target].to_numpy(dtype=float), list(columns)
    )


def fit_enet(
    frame: pd.DataFrame, features: Sequence[str], target: str, alpha: float, l1_ratio: float
) -> LinearFit:
    """Elastic net with the penalty on standardized inputs; zero coefficients are dropped."""
    x = _xy(frame, [f"f_{name}" for name in features])
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=200_000, tol=1e-10)
    fit = _standardized_fit(model, x, frame[target].to_numpy(dtype=float), features)
    return LinearFit(fit.intercept, {k: c for k, c in fit.coefs.items() if c != 0.0})


def fit_platt_slope(edge: np.ndarray[Any, Any], won: np.ndarray[Any, Any], sd: float) -> float:
    """Slope-only logistic fit ``P(won) = sigmoid(a * edge / sd)`` by Newton's method."""
    x = np.asarray(edge, dtype=float) / sd
    y = np.asarray(won, dtype=float)
    if len(x) == 0 or not np.any(x):
        raise ValueError("calibration needs at least one non-zero edge")
    a = 0.0
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-a * x))
        grad = float(np.sum((y - p) * x))
        hess = float(np.sum(p * (1.0 - p) * x * x))
        step = grad / hess
        a += step
        if abs(step) < 1e-12:
            break
    return a


def log_loss(prob: np.ndarray[Any, Any], won: np.ndarray[Any, Any]) -> float:
    p = np.clip(np.asarray(prob, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(won, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _platt(edge: np.ndarray[Any, Any], a: float, sd: float) -> np.ndarray[Any, Any]:
    out: np.ndarray[Any, Any] = 1.0 / (1.0 + np.exp(-a * np.asarray(edge, dtype=float) / sd))
    return out


def _served_margin(frame: pd.DataFrame, stacked: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Apply the production QB-value adjustment (``stats_qb_adjust.adjust``) to a base margin,
    using the QB-value inputs the replay recorded for each game."""
    m = stats_qb_adjust.MARGIN_STACK
    qb_diff = np.asarray(frame["qbadj_qb_value_diff"], dtype=float)
    out: np.ndarray[Any, Any] = (
        m["intercept"] + m["margin"] * np.asarray(stacked, dtype=float) + m["qb_diff"] * qb_diff
    )
    return out


def _served_total(frame: pd.DataFrame, total: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    t = stats_qb_adjust.TOTAL_STACK
    out: np.ndarray[Any, Any] = (
        t["intercept"]
        + t["total"] * np.asarray(total, dtype=float)
        + t["qb_sum"] * np.asarray(frame["qbadj_qb_value_sum"], dtype=float)
        + t["backup_sum"] * np.asarray(frame["qbadj_backup_sum"], dtype=float)
    )
    return out


def _cover_sample(frame: pd.DataFrame, margin: np.ndarray[Any, Any]) -> tuple[Any, Any]:
    edge = margin - frame["spread_line"].to_numpy(dtype=float)
    diff = (frame["result"] - frame["spread_line"]).to_numpy(dtype=float)
    keep = (diff != 0) & ~np.isnan(diff)
    return edge[keep], (diff[keep] > 0).astype(float)


def _over_sample(frame: pd.DataFrame, total: np.ndarray[Any, Any]) -> tuple[Any, Any]:
    edge = total - frame["total_line"].to_numpy(dtype=float)
    diff = (frame["total"] - frame["total_line"]).to_numpy(dtype=float)
    keep = (diff != 0) & ~np.isnan(diff)
    return edge[keep], (diff[keep] > 0).astype(float)


def _mae(pred: np.ndarray[Any, Any], actual: pd.Series[Any]) -> float:
    return float(np.mean(np.abs(np.asarray(pred, dtype=float) - actual.to_numpy(dtype=float))))


def _require(frame: pd.DataFrame) -> None:
    needed = {
        "season",
        "qbadj_margin",
        "qbadj_total",
        "qbadj_qb_value_diff",
        "qbadj_qb_value_sum",
        "qbadj_backup_sum",
        "stacked",
        "v4",
        "v3_total",
        *V4_INPUTS.values(),
        *(f"f_{name}" for name in TOTAL_INPUTS),
        *OUTCOME_COLUMNS,
    }
    missing = sorted(needed - set(frame.columns))
    if missing:
        raise ValueError(f"feature table is missing columns: {missing}")


def refit(
    frame: pd.DataFrame, config: RefitConfig | None = None, *, score_test: bool = True
) -> RefitResult:
    """Refit v4, elastic net, stack, v3 total and the Platt slopes; score the test seasons once.

    ``score_test=False`` is the training-only path: the test seasons are dropped before any
    fit, nothing is predicted or scored on them, ``result.test`` is empty and
    ``result.metrics`` is ``{}``. The default (True) is unchanged.
    """
    config = config or RefitConfig()
    _require(frame)
    if frame["result"].isna().any():
        raise ValueError("feature table has games without a final result")
    data = frame.copy()
    if not score_test:
        data = data[~data["season"].isin(config.test_seasons)]
    train = data[data["season"].isin(config.train_seasons)]
    test = data[data["season"].isin(config.test_seasons)].copy()
    if train.empty or (score_test and test.empty):
        raise ValueError("train or test seasons have no completed games")
    features = enet_feature_columns(data)
    total_cols = {name: f"f_{name}" for name in TOTAL_INPUTS}

    oof_parts = []
    for season in config.fold_seasons:
        fit_rows = train[train["season"] < season]
        fold = train[train["season"] == season].copy()
        if fit_rows.empty or fold.empty:
            raise ValueError(f"fold {season} has no fit or score rows")
        enet_f = fit_enet(fit_rows, features, "result", config.enet_alpha, config.enet_l1_ratio)
        v4_f = fit_ridge(fit_rows, V4_INPUTS, "result", config.v4_alpha)
        tot_f = fit_ridge(fit_rows, total_cols, "total", config.total_alpha)
        fold["oof_enet"] = enet_f.predict(fold, {k: f"f_{k}" for k in enet_f.coefs})
        fold["oof_v4"] = v4_f.predict(fold, V4_INPUTS)
        fold["oof_total"] = tot_f.predict(fold, total_cols)
        oof_parts.append(fold)
    oof = pd.concat(oof_parts, ignore_index=True)

    stack_cols = {"enet": "oof_enet", "v4": "oof_v4"}
    stack = fit_ridge(oof, stack_cols, "result", config.stack_alpha)
    oof["oof_stacked"] = stack.predict(oof, stack_cols)
    # Nested walk-forward stack for the cover calibration: fold Y's stacked margin comes from a
    # stack fit on out-of-fold rows of earlier folds only, so no calibration edge is in-sample.
    oof["cal_stacked"] = np.nan
    for season in config.fold_seasons[1:]:
        earlier = oof["season"] < season
        nested = fit_ridge(oof[earlier], stack_cols, "result", config.stack_alpha)
        rows = oof["season"] == season
        oof.loc[rows, "cal_stacked"] = nested.predict(oof[rows], stack_cols)
    cal_rows = oof[oof["cal_stacked"].notna()]

    cover_edge, cover_won = _cover_sample(
        cal_rows, _served_margin(cal_rows, cal_rows["cal_stacked"].to_numpy())
    )
    over_edge, over_won = _over_sample(oof, _served_total(oof, oof["oof_total"].to_numpy()))
    cal_cover_a = fit_platt_slope(cover_edge, cover_won, config.cover_sd)
    cal_over_a = fit_platt_slope(over_edge, over_won, config.over_sd)

    enet = fit_enet(train, features, "result", config.enet_alpha, config.enet_l1_ratio)
    v4 = fit_ridge(train, V4_INPUTS, "result", config.v4_alpha)
    total = fit_ridge(train, total_cols, "total", config.total_alpha)

    if score_test:
        test["refit_enet"] = enet.predict(test, {k: f"f_{k}" for k in enet.coefs})
        test["refit_v4"] = v4.predict(test, V4_INPUTS)
        test["refit_stacked"] = stack.predict(test, {"enet": "refit_enet", "v4": "refit_v4"})
        test["refit_total"] = total.predict(test, total_cols)

    result = RefitResult(
        config, features, v4, enet, stack, total, cal_cover_a, cal_over_a, oof, test, len(train)
    )
    if score_test:
        result.metrics = _metrics(result)
    return result


def _metrics(r: RefitResult) -> dict[str, Any]:
    t = r.test
    served_refit_m = _served_margin(t, t["refit_stacked"].to_numpy())
    served_refit_t = _served_total(t, t["refit_total"].to_numpy())
    committed_m = t["qbadj_margin"].to_numpy(dtype=float)
    committed_t = t["qbadj_total"].to_numpy(dtype=float)

    def cal_block(
        sample: tuple[Any, Any], a_refit: float, a_committed: float, sd: float
    ) -> dict[str, float | int]:
        edge, won = sample
        return {
            "n": len(won),
            "base_rate": round(float(np.mean(won)), 4),
            "log_loss_coin": round(math.log(2), 4),
            "log_loss_refit_cal": round(log_loss(_platt(edge, a_refit, sd), won), 4),
            "log_loss_committed_cal": round(log_loss(_platt(edge, a_committed, sd), won), 4),
            "hit_rate_edge_sign": round(float(np.mean((edge > 0) == (won > 0))), 4),
        }

    def mae_block(frame: pd.DataFrame, serve: dict[str, Any], actual: str, line: str) -> Any:
        out = {k: round(_mae(v, frame[actual]), 3) for k, v in serve.items()}
        out["close"] = round(_mae(frame[line].to_numpy(dtype=float), frame[actual]), 3)
        return out

    test_seasons = sorted(int(s) for s in t["season"].unique())
    return {
        "n_train_games": r.n_train,
        "n_oof_games": len(r.oof),
        "n_cover_calibration_games": int(r.oof["cal_stacked"].notna().sum()),
        "cover_calibration_seasons": sorted(
            int(x) for x in r.oof.loc[r.oof["cal_stacked"].notna(), "season"].unique()
        ),
        "fitted_slopes": {"cover_a": round(r.cal_cover_a, 5), "over_a": round(r.cal_over_a, 5)},
        "n_test_games": len(t),
        "test_seasons": test_seasons,
        "margin_mae": mae_block(
            t,
            {
                "refit_served": served_refit_m,
                "refit_stacked": t["refit_stacked"].to_numpy(),
                "refit_v4": t["refit_v4"].to_numpy(),
                "committed_served": committed_m,
                "committed_stacked": t["stacked"].to_numpy(dtype=float),
                "committed_v4": t["v4"].to_numpy(dtype=float),
            },
            "result",
            "spread_line",
        ),
        "total_mae": mae_block(
            t,
            {
                "refit_served": served_refit_t,
                "refit_v3": t["refit_total"].to_numpy(),
                "committed_served": committed_t,
                "committed_v3": t["v3_total"].to_numpy(dtype=float),
            },
            "total",
            "total_line",
        ),
        "cover_calibration_test": cal_block(
            _cover_sample(t, served_refit_m),
            r.cal_cover_a,
            float(stats_joint_coefs.CAL_COVER["a"]),
            r.config.cover_sd,
        ),
        "cover_calibration_test_committed_projection": cal_block(
            _cover_sample(t, committed_m),
            r.cal_cover_a,
            float(stats_joint_coefs.CAL_COVER["a"]),
            r.config.cover_sd,
        ),
        "over_calibration_test": cal_block(
            _over_sample(t, served_refit_t),
            r.cal_over_a,
            float(stats_joint_coefs.CAL_OVER["a"]),
            r.config.over_sd,
        ),
        "over_calibration_test_committed_projection": cal_block(
            _over_sample(t, committed_t),
            r.cal_over_a,
            float(stats_joint_coefs.CAL_OVER["a"]),
            r.config.over_sd,
        ),
    }


def committed_coefficients() -> dict[str, Any]:
    """The coefficients production serves today, in the same layout as :func:`coefficients`."""
    return {
        "v4": dict(stats_ensemble.STACK_MARGIN_AVAIL),
        "enet": {"intercept": stats_joint_coefs.ENET_INTERCEPT, **stats_joint_coefs.ENET_COEFS},
        "stack": dict(stats_joint_coefs.STACK),
        "total_v3": dict(stats_joint_coefs.TOTAL_V3),
        "cal_cover": dict(stats_joint_coefs.CAL_COVER),
        "cal_over": dict(stats_joint_coefs.CAL_OVER),
    }


def coefficients(r: RefitResult) -> dict[str, Any]:
    return {
        "v4": r.v4.as_dict(5),
        "enet": r.enet.as_dict(6),
        "stack": r.stack.as_dict(6),
        "total_v3": r.total.as_dict(6),
        "cal_cover": {"a": round(r.cal_cover_a, 5), "b": 0.0, "sd": r.config.cover_sd},
        "cal_over": {"a": round(r.cal_over_a, 5), "b": 0.0, "sd": r.config.over_sd},
    }


def coefficient_diff(refit: Mapping[str, Any], committed: Mapping[str, Any]) -> dict[str, Any]:
    """Per block: refit and committed values side by side, plus terms only one side has."""
    out: dict[str, Any] = {}
    for block, ref in refit.items():
        com = committed.get(block, {})
        names = sorted(set(ref) | set(com))
        out[block] = {
            name: {"refit": ref.get(name, 0.0), "committed": com.get(name, 0.0)} for name in names
        }
    return out
