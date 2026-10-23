"""Walk-forward derivation + backtest for the five stub-quality card targets.

Targets: home_win, home_win_1h, home_win_1q (classification, ties excluded like the
training labels), over_1q (1Q total points), away_team_total_1q (away 1Q points).

Inputs are the stats-only stats_ensemble_v5_joint pregame predictions (pred_margin,
pred_total); market lines never enter. Protocol:
  * tune on expanding walk-forward folds 2018-2022 (fit on seasons < S, score season S;
    the stats predictions themselves are walk-forward from 2015 data);
  * freeze coefficients fit on 2017-2022;
  * report 2023-2025 (must not be worse than baseline) and 2026 (primary holdout) once.
Baselines: the card's current derivation (FG: platt_margin_2018_2022; 1H/1Q win:
normal CDF of the FG-share segment margin; 1Q totals: FG-share means with
SEGMENT_PARAMS sigmas), the training-mean/base rate, and the current stub artifact
(market-anchored family) where it published a value.
Usage: .venv/bin/python scripts/research/stub_targets_20261022/backtest.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import data
from gbsv_nfl.models.stats_ensemble import calibrated_home_win_prob
from gbsv_nfl.pipeline.board_preview_segments import SEGMENT_PARAMS, _sigmas

TUNE = range(2018, 2023)
FREEZE_TRAIN = range(2017, 2023)
HOLDOUT_RECENT = (2023, 2024, 2025)
HOLDOUT_PRIMARY = (2026,)
EPS = 1e-6


def _phi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def frame():
    df = data.load()
    df["y_home_win"] = np.where(df.fg_h == df.fg_a, np.nan, (df.fg_h > df.fg_a).astype(float))
    df["y_home_win_1h"] = np.where(df.h1_h == df.h1_a, np.nan, (df.h1_h > df.h1_a).astype(float))
    df["y_home_win_1q"] = np.where(df.q1_h == df.q1_a, np.nan, (df.q1_h > df.q1_a).astype(float))
    df["y_over_1q"] = df.q1_h + df.q1_a
    df["y_away_team_total_1q"] = df.q1_a
    return df


# ---------- current card derivations (baseline) ----------
def current_p(df, target):
    if target == "home_win":
        return np.array([calibrated_home_win_prob(m) for m in df.pred_margin])
    seg = "1h" if target.endswith("1h") else "1q"
    kh, ka = SEGMENT_PARAMS[seg][:2]
    m = kh * df.pred_home - ka * df.pred_away
    return _phi(m.to_numpy() / _sigmas(seg)["margin"])


def current_mu_sigma(df, target):
    kh, ka = SEGMENT_PARAMS["1q"][:2]
    sig = _sigmas("1q")
    if target == "over_1q":
        return (kh * df.pred_home + ka * df.pred_away).to_numpy(), sig["total"]
    return (ka * df.pred_away).to_numpy(), sig["team"]


# ---------- candidate derivations ----------
def cls_features(df, target):
    return df[["pred_margin"]].to_numpy()


def reg_features(df, target):
    if target == "over_1q":
        return df[["pred_total"]].to_numpy()
    return df[["pred_away", "pred_home"]].to_numpy()


def fit_cls(train, target, C):
    y = train[f"y_{target}"]
    ok = y.notna()
    m = LogisticRegression(C=C)
    m.fit(cls_features(train[ok], target), y[ok])
    return m


def fit_reg(train, target):
    m = LinearRegression().fit(reg_features(train, target), train[f"y_{target}"])
    resid = train[f"y_{target}"] - m.predict(reg_features(train, target))
    return m, float(np.std(resid, ddof=len(m.coef_) + 1))


def eval_cls(df, target, p):
    y = df[f"y_{target}"]
    ok = y.notna().to_numpy()
    return {
        "n": int(ok.sum()),
        "logloss": logloss(p[ok], y[ok].to_numpy()),
        "brier": brier(p[ok], y[ok].to_numpy()),
    }


def eval_reg(df, target, mu, sigma):
    y = df[f"y_{target}"].to_numpy()
    r = y - mu
    cover = float(np.mean(np.abs(r) <= sigma))
    # Gaussian NLL with continuity on integer points: P(y-0.5 < Y < y+0.5)
    lo = _phi((y - 0.5 - mu) / sigma)
    hi = _phi((y + 0.5 - mu) / sigma)
    nll = float(-np.mean(np.log(np.clip(hi - lo, EPS, 1))))
    return {
        "n": len(y),
        "mae": float(np.mean(np.abs(r))),
        "rmse": float(np.sqrt(np.mean(r * r))),
        "one_sigma_coverage": cover,
        "discrete_nll": nll,
    }


def main() -> None:
    df = frame()
    out: dict = {"protocol": __doc__.split("Usage")[0].strip(), "targets": {}}
    for target in data.TARGETS:
        res: dict = {}
        is_cls = target.startswith("home_win")
        # 1) tune: walk-forward 2018-2022 over regularisation (cls) -- reg has no knobs
        if is_cls:
            grid = {}
            for C in (0.01, 0.1, 1.0, 10.0):
                ll = []
                for s in TUNE:
                    tr, te = df[df.season < s], df[df.season == s]
                    m = fit_cls(tr, target, C)
                    ll.append(
                        eval_cls(te, target, m.predict_proba(cls_features(te, target))[:, 1])[
                            "logloss"
                        ]
                    )
                grid[C] = float(np.mean(ll))
            best_c = min(grid, key=grid.get)
            res["tune_logloss_by_C"] = grid
            res["chosen_C"] = best_c
            frozen = fit_cls(df[df.season.isin(FREEZE_TRAIN)], target, best_c)
            res["coef"] = {"a": float(frozen.coef_[0][0]), "b": float(frozen.intercept_[0])}
        else:
            wf = []
            for s in TUNE:
                tr, te = df[df.season < s], df[df.season == s]
                m, sd = fit_reg(tr, target)
                wf.append(eval_reg(te, target, m.predict(reg_features(te, target)), sd)["mae"])
            res["tune_walk_forward_mae"] = float(np.mean(wf))
            frozen, sd = fit_reg(df[df.season.isin(FREEZE_TRAIN)], target)
            res["coef"] = {
                "intercept": float(frozen.intercept_),
                "coef": [float(c) for c in frozen.coef_],
                "sigma": sd,
            }
        train = df[df.season.isin(FREEZE_TRAIN)]
        for label, seasons in (
            ("tune_2018_2022", tuple(TUNE)),
            ("holdout_2023_2025", HOLDOUT_RECENT),
            ("holdout_2026", HOLDOUT_PRIMARY),
        ):
            te = df[df.season.isin(seasons)]
            row: dict = {}
            if is_cls:
                if label == "tune_2018_2022":
                    p = np.concatenate(
                        [
                            fit_cls(df[df.season < s], target, res["chosen_C"]).predict_proba(
                                cls_features(df[df.season == s], target)
                            )[:, 1]
                            for s in TUNE
                        ]
                    )
                    te = df[df.season.isin(TUNE)].sort_values("season", kind="stable")
                    te = df[df.season.isin(TUNE)]
                    te = te.assign(_o=te.season).sort_values("_o", kind="stable")
                else:
                    p = frozen.predict_proba(cls_features(te, target))[:, 1]
                row["candidate"] = eval_cls(te, target, p)
                row["baseline_current"] = eval_cls(te, target, current_p(te, target))
                ytr = train[f"y_{target}"].dropna().mean()
                row["baseline_base_rate"] = eval_cls(te, target, np.full(len(te), ytr))
                sp = te[f"stub_p_{target}"].astype(float)
                if sp.notna().sum() >= 50:
                    ok = sp.notna().to_numpy()
                    sub = te[ok]
                    row["stub_artifact_same_games"] = eval_cls(sub, target, sp[ok].to_numpy())
                    row["candidate_same_games_as_stub"] = eval_cls(sub, target, p[ok])
                if target == "home_win":
                    mk = te.market_home_prob_novig.astype(float)
                    ok = mk.notna().to_numpy()
                    row["market_no_vig_close_same_games"] = eval_cls(
                        te[ok], target, mk[ok].to_numpy()
                    )
                    row["candidate_same_games_as_market"] = eval_cls(te[ok], target, p[ok])
            else:
                if label == "tune_2018_2022":
                    parts, mus, sds = [], [], []
                    for s in TUNE:
                        m, sd = fit_reg(df[df.season < s], target)
                        t = df[df.season == s]
                        parts.append(t)
                        mus.append(m.predict(reg_features(t, target)))
                        sds.append(np.full(len(t), sd))
                    import pandas as pd

                    te = pd.concat(parts)
                    mu = np.concatenate(mus)
                    sig = np.concatenate(sds)
                else:
                    mu, sig = frozen.predict(reg_features(te, target)), sd
                row["candidate"] = eval_reg(te, target, mu, sig)
                cmu, csd = current_mu_sigma(te, target)
                row["baseline_current"] = eval_reg(te, target, cmu, csd)
                ym = train[f"y_{target}"].mean()
                row["baseline_training_mean"] = eval_reg(
                    te, target, np.full(len(te), ym), float(train[f"y_{target}"].std())
                )
                smu = te[f"stub_mu_{target}"].astype(float)
                ok = smu.notna().to_numpy()
                if ok.sum() >= 50:
                    row["stub_artifact_same_games"] = eval_reg(
                        te[ok], target, smu[ok].to_numpy(), sig if np.isscalar(sig) else sig[ok]
                    )
                    row["candidate_same_games_as_stub"] = eval_reg(
                        te[ok], target, mu[ok], sig if np.isscalar(sig) else sig[ok]
                    )
            res[label] = row
        # gate: 2023-25 candidate not worse than current baseline and better than base rate
        key = "logloss" if is_cls else "discrete_nll"
        h = res["holdout_2023_2025"]
        naive = h.get("baseline_base_rate") or h.get("baseline_training_mean")
        res["gate"] = {
            "metric": key,
            "recent_not_worse_than_current": h["candidate"][key]
            <= h["baseline_current"][key] + 1e-9,
            "recent_better_than_naive": h["candidate"][key] < naive[key],
            "recent_not_worse_than_stub": (
                None
                if "stub_artifact_same_games" not in h
                else h["candidate_same_games_as_stub"][key]
                <= h["stub_artifact_same_games"][key] + 1e-9
            ),
            "holdout_2026_better_than_naive": res["holdout_2026"]["candidate"][key]
            < (
                res["holdout_2026"].get("baseline_base_rate")
                or res["holdout_2026"].get("baseline_training_mean")
            )[key],
        }
        # Shipped derivation = the card's current one (refits did not beat it, except a
        # marginal 1H Platt gain not shipped to keep the 1H score and win prob coherent).
        cur = h["baseline_current"][key]
        cur26 = res["holdout_2026"]["baseline_current"][key]
        naive26 = res["holdout_2026"].get("baseline_base_rate") or res["holdout_2026"].get(
            "baseline_training_mean"
        )
        res["gate_shipped_current_derivation"] = {
            "recent_better_than_naive": cur < naive[key],
            "holdout_2026_better_than_naive": cur26 < naive26[key],
            "recent_not_worse_than_market_anchored_stub": (
                None
                if "stub_artifact_same_games" not in h
                else h["baseline_current"][key] <= h["stub_artifact_same_games"][key]
            ),
        }
        res["shipped"] = bool(
            res["gate_shipped_current_derivation"]["recent_better_than_naive"]
            and res["gate_shipped_current_derivation"]["holdout_2026_better_than_naive"]
        )
        out["targets"][target] = res
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
