"""Reproducible refit of ``board_preview_segments.SEGMENT_PARAMS`` (segment shares, SDs, rho).

``SEGMENT_PARAMS[seg] = (home share, away share, home resid sd, away resid sd, rho)`` scales the
stats ensemble's predicted FG home/away points to segment means and prices segment scores as a
bivariate Normal. The committed values were "fit on 3,106 nflverse games 2015-2026 (period scores
vs stats-only predictions)"; the fitter was never in the repo. Here:

* Predictions: the served FG projection replayed point in time by
  ``scripts/research/score_gap/backtest_joint.py`` (``pred_margin`` / ``pred_total`` ->
  home = (total + margin) / 2, away = (total - margin) / 2). Market lines never enter.
* Outcomes: 1Q/1H/FG points per team from nflverse pbp (``refit_common.segment_outcomes``).
* Share: ratio of means, sum(segment points) / sum(predicted FG points), per side (so the segment
  mean is unbiased on the fit seasons). FG shares are fixed at 1 (team totals sum to the score).
* SDs: sample sd of (segment points - share x predicted FG points) per side; rho: their Pearson
  correlation.
* Season-ordered: fit on train seasons, scored once on later test seasons. The replay's
  predictions for train seasons are in-sample for the committed joint coefficients (fit
  2016-2022), so train residual SDs can be slightly optimistic; the test block shows the out of
  sample residuals.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models.refit_common import discrete_normal_nll, normal_cdf
from gbsv_nfl.pipeline.board_preview_segments import SEGMENT_PARAMS

SEGMENTS: dict[str, str] = {"fg": "fg", "1h": "h1", "1q": "q1"}
Params = tuple[float, float, float, float, float]


@dataclass(frozen=True)
class ParamsConfig:
    train_seasons: tuple[int, ...] = tuple(range(2016, 2023))
    test_seasons: tuple[int, ...] = (2023, 2024, 2025)

    def __post_init__(self) -> None:
        if set(self.train_seasons) & set(self.test_seasons):
            raise ValueError("train and test seasons overlap")
        if max(self.train_seasons) >= min(self.test_seasons):
            raise ValueError("test seasons must come after every train season")


def build_frame(replay: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Join replayed FG predictions with segment outcomes, one row per game (both required)."""
    need = {"game_id", "season", "pred_margin", "pred_total"}
    missing = sorted(need - set(replay.columns))
    if missing:
        raise ValueError(f"replay table is missing columns: {missing}")
    if replay["game_id"].duplicated().any():
        raise ValueError("replay table repeats game_id")
    merged = replay.loc[:, sorted(need)].merge(
        outcomes.drop(columns=["season"]),
        on="game_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = merged.loc[merged["_merge"] != "both", "game_id"]
    if not unmatched.empty:
        raise ValueError(f"{len(unmatched)} replay games have no outcome: {sorted(unmatched)[:5]}")
    merged = merged.drop(columns="_merge")
    merged["pred_home"] = (merged["pred_total"] + merged["pred_margin"]) / 2
    merged["pred_away"] = (merged["pred_total"] - merged["pred_margin"]) / 2
    return merged


def fit_params(frame: pd.DataFrame) -> dict[str, Params]:
    if len(frame) < 3:
        raise ValueError("need at least three games")
    out: dict[str, Params] = {}
    ph = frame["pred_home"].to_numpy(dtype=float)
    pa = frame["pred_away"].to_numpy(dtype=float)
    for seg, col in SEGMENTS.items():
        yh = frame[f"{col}_h"].to_numpy(dtype=float)
        ya = frame[f"{col}_a"].to_numpy(dtype=float)
        kh, ka = (1.0, 1.0) if seg == "fg" else (yh.sum() / ph.sum(), ya.sum() / pa.sum())
        rh, ra = yh - kh * ph, ya - ka * pa
        rho = float(np.corrcoef(rh, ra)[0, 1])
        out[seg] = (float(kh), float(ka), float(rh.std(ddof=1)), float(ra.std(ddof=1)), rho)
    return out


def sigmas(params: Params) -> dict[str, float]:
    """Margin, total and team SDs (the ``board_preview_segments._sigmas`` formulas)."""
    _, _, sh, sa, rho = params
    return {
        "margin": math.sqrt(sh * sh + sa * sa - 2 * rho * sh * sa),
        "total": math.sqrt(sh * sh + sa * sa + 2 * rho * sh * sa),
        "team": (sh + sa) / 2,
    }


def evaluate(frame: pd.DataFrame, params: Mapping[str, Params]) -> dict[str, Any]:
    """Per segment: MAE/bias of the share-scaled means and discrete Normal NLL / 1-sd coverage."""
    out: dict[str, Any] = {"n_games": len(frame)}
    ph = frame["pred_home"].to_numpy(dtype=float)
    pa = frame["pred_away"].to_numpy(dtype=float)
    for seg, col in SEGMENTS.items():
        kh, ka, sh, sa, _ = params[seg]
        sig = sigmas(params[seg])
        yh = frame[f"{col}_h"].to_numpy(dtype=float)
        ya = frame[f"{col}_a"].to_numpy(dtype=float)
        mh, ma = kh * ph, ka * pa
        block: dict[str, Any] = {}
        for name, mu, y, sd in (
            ("home", mh, yh, sh),
            ("away", ma, ya, sa),
            ("margin", mh - ma, yh - ya, sig["margin"]),
            ("total", mh + ma, yh + ya, sig["total"]),
        ):
            resid = y - mu
            block[name] = {
                "mae": round(float(np.mean(np.abs(resid))), 4),
                "bias_actual_minus_mean": round(float(np.mean(resid)), 4),
                "resid_sd": round(float(resid.std(ddof=1)), 4),
                "model_sd": round(sd, 4),
                "nll": round(discrete_normal_nll(y, mu, sd), 5),
                "one_sd_coverage": round(float(np.mean(np.abs(resid) <= sd)), 4),
            }
        out[seg] = block
    return out


def _game_nll(y: Any, mu: Any, sd: float) -> np.ndarray[Any, Any]:
    a, m = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    mass = normal_cdf((a + 0.5 - m) / sd) - normal_cdf((a - 0.5 - m) / sd)
    out: np.ndarray[Any, Any] = -np.log(np.clip(mass, 1e-12, 1.0))
    return out


def paired_nll_diff(
    frame: pd.DataFrame, candidate: Mapping[str, Params], reference: Mapping[str, Params]
) -> dict[str, Any]:
    """Per segment and outcome: mean NLL(candidate) - NLL(reference) and its paired SE."""
    ph = frame["pred_home"].to_numpy(dtype=float)
    pa = frame["pred_away"].to_numpy(dtype=float)
    out: dict[str, Any] = {}
    for seg, col in SEGMENTS.items():
        yh = frame[f"{col}_h"].to_numpy(dtype=float)
        ya = frame[f"{col}_a"].to_numpy(dtype=float)
        parts: dict[str, list[np.ndarray[Any, Any]]] = {}
        for params in (candidate[seg], reference[seg]):
            kh, ka, sh, sa, _ = params
            sig = sigmas(params)
            mh, ma = kh * ph, ka * pa
            for name, mu, y, sd in (
                ("home", mh, yh, sh),
                ("away", ma, ya, sa),
                ("margin", mh - ma, yh - ya, sig["margin"]),
                ("total", mh + ma, yh + ya, sig["total"]),
            ):
                parts.setdefault(name, []).append(_game_nll(y, mu, sd))
        out[seg] = {
            name: {
                "diff": round(float(np.mean(c - r)), 5),
                "se": round(float(np.std(c - r, ddof=1) / np.sqrt(len(c))), 5),
            }
            for name, (c, r) in parts.items()
        }
    return out


def as_dict(params: Mapping[str, Params], digits: int = 4) -> dict[str, list[float]]:
    return {seg: [round(v, digits) for v in params[seg]] for seg in SEGMENTS}


def committed() -> dict[str, Params]:
    return {seg: SEGMENT_PARAMS[seg] for seg in SEGMENTS}


def refit(frame: pd.DataFrame, config: ParamsConfig | None = None) -> dict[str, Any]:
    config = config or ParamsConfig()
    train = frame[frame["season"].isin(config.train_seasons)]
    test = frame[frame["season"].isin(config.test_seasons)]
    if train.empty or test.empty:
        raise ValueError("train or test seasons have no games")
    fitted = fit_params(train)
    all_seasons = fit_params(
        frame[frame["season"].isin([*config.train_seasons, *config.test_seasons])]
    )
    return {
        "train_fit": fitted,
        "all_seasons_fit": all_seasons,
        "metrics": {
            "n_train_games": len(train),
            "n_test_games": len(test),
            "test_committed": evaluate(test, committed()),
            "test_refit": evaluate(test, fitted),
            "test_paired_nll_refit_minus_committed": paired_nll_diff(test, fitted, committed()),
            "train_refit": evaluate(train, fitted),
        },
    }


def param_diff(refit_params: Mapping[str, Params], seasons: Sequence[int]) -> dict[str, Any]:
    names = ("home_share", "away_share", "home_sd", "away_sd", "rho")
    return {
        "fit_seasons": [min(seasons), max(seasons)],
        **{
            seg: {
                n: {"refit": round(r, 4), "committed": c}
                for n, r, c in zip(names, refit_params[seg], SEGMENT_PARAMS[seg], strict=True)
            }
            for seg in SEGMENTS
        },
    }
