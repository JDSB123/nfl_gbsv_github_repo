"""Walk-forward revalidation of the card's stats-only spread/total/team-total targets
after the QB identity correction (gsis_or_unique_name_v2, PR 912).

Projection sources (market lines never enter):
  FG  stats_ensemble_v5_joint pregame walk-forward (scripts/research/score_gap/
      backtest_joint.py --mode pregame) run on main a5537f0, seasons 2017-2026; the joint
      model itself is fit walk-forward from 2015 data.
  1H/1Q stats_segment_ridge_v1 features (EWMA of prior games, nflverse pbp 2015-2026);
      ridge refit walk-forward on seasons < S (tuning 2018-2022) and frozen on 2015-2022
      for the holdouts, plus the shipped coefficients (fit 2015-2025, in-sample for
      2023-25, so only their 2026 numbers are out of sample).
Card derivation under test: Normal(mu, sigma) with the card's sigmas
(FG_SIGMA_MARGIN / FG_SIGMA_TOTAL, _sigmas(seg)), mu = predicted margin / total / team
score -- exactly stats_card_source.stats_projection. Binary probabilities now use
production continuity correction and condition on no push (parity correction 2026-10-25).
Previously generated result files must be rerun; this code change is not revalidation.

Protocol: tune on 2018-2022 walk-forward (sigma check; ridge refit for segments), freeze
on <= 2022, report 2023-2025 (must not be worse than naive and must not degrade vs the
tuning period) and 2026 (primary holdout, must beat naive). Metrics: winner % (spread
targets), MAE, discrete NLL, Brier (home win for margins, P(above training mean)
otherwise; naive = prior-period rate), calibration (ECE of the binary probability,
1-sigma coverage). FG spread/total vs the nflverse closing line is reported separately
as market evidence (not part of the accuracy gate).
Usage: PYTHONPATH=src .venv/bin/python scripts/research/stats_reval_20261023/backtest.py
Env: BT_DIR, BT26_DIR, NFV (nflverse cache with fresh games.csv + pbp_2026).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from gbsv_nfl.models import segment_scores as ss
from gbsv_nfl.models.normal_outcome import over_probability
from gbsv_nfl.models.segment_score_coefs import COEFS
from gbsv_nfl.pipeline.board_preview_segments import _sigmas
from gbsv_nfl.pipeline.board_pricing import FG_SIGMA_MARGIN, FG_SIGMA_TOTAL

BT_DIR = os.environ.get("BT_DIR", "/workspace/reval_1023/bt")
BT26_DIR = os.environ.get("BT26_DIR", "/workspace/reval_1023/bt26")
NFV = os.environ.get("NFV", "/workspace/reval_1023/nfv")
OUT = os.environ.get("OUT", str(Path(__file__).parent / "results.json"))
TUNE = tuple(range(2018, 2023))
RECENT = (2023, 2024, 2025)
PRIMARY = (2026,)
EPS = 1e-6
AL = {"STL": "LA", "SD": "LAC", "OAK": "LV"}

TARGETS = {
    # target: (segment, kind)
    "home_cover": ("fg", "margin"),
    "over": ("fg", "total"),
    "home_team_total": ("fg", "home"),
    "away_team_total": ("fg", "away"),
    "home_cover_1h": ("1h", "margin"),
    "over_1h": ("1h", "total"),
    "home_team_total_1h": ("1h", "home"),
    "away_team_total_1h": ("1h", "away"),
    "home_cover_1q": ("1q", "margin"),
    "over_1q": ("1q", "total"),
    "home_team_total_1q": ("1q", "home"),
}


def phi(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def conditional_probabilities(mu, sigma, line):
    """Use the exact production integer-outcome rule, not a continuous CDF shortcut.

    Here ``line`` is an outcome threshold (home expected margin for nflverse
    spreads), not a sportsbook home handicap. P(margin > line) is therefore
    identical to cover_probability(mu, sigma, -line).
    """
    means, scales, lines = np.broadcast_arrays(
        np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float), np.asarray(line, dtype=float)
    )
    values = (
        over_probability(float(m), float(s), float(bound)).p_primary
        for m, s, bound in zip(means.flat, scales.flat, lines.flat, strict=True)
    )
    return np.fromiter(values, dtype=float, count=means.size).reshape(means.shape)


def card_sigma(seg: str, kind: str) -> float:
    if seg == "fg" and kind == "margin":
        return FG_SIGMA_MARGIN
    if seg == "fg" and kind == "total":
        return FG_SIGMA_TOTAL
    s = _sigmas(seg)
    return {"margin": s["margin"], "total": s["total"]}.get(kind, s["team"])


# ---------------------------------------------------------------- data
def games() -> pd.DataFrame:
    g = pd.read_csv(f"{NFV}/games.csv")
    g = g[g.game_type.isin(["REG", "WC", "DIV", "CON", "SB"]) & g.home_score.notna()]
    return g[
        [
            "game_id",
            "season",
            "week",
            "gameday",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "spread_line",
            "total_line",
        ]
    ]


def segment_rows() -> list[tuple]:
    rows: list[tuple] = []
    for s in range(2015, 2027):
        with open(f"{NFV}/pbp_{s}.csv.gz", "rb") as fh:
            rows.extend(ss.aggregate_segment_pbp(fh.read()))
    return rows


def seg_design(rows, g: pd.DataFrame) -> pd.DataFrame:
    """Per game: features of both teams from prior games + segment actuals."""
    vi = {v: i for i, v in enumerate(ss.VARS)}
    act = {(r[1], r[2]): r for r in rows}
    by_date = sorted({str(r[0]) for r in rows})
    feats_cache: dict[str, dict] = {}
    out = []
    for gm in g.itertuples():
        d = str(gm.gameday)
        if d not in feats_cache:
            feats_cache[d] = ss.team_features(rows, d)
        f = feats_cache[d]
        h, a = AL.get(gm.home_team, gm.home_team), AL.get(gm.away_team, gm.away_team)
        rh, ra = act.get((gm.game_id, h)), act.get((gm.game_id, a))
        if h not in f or a not in f or rh is None or ra is None:
            continue
        rec = {"game_id": gm.game_id, "season": gm.season, "fh": f[h], "fa": f[a]}
        for seg in ("q1", "h1"):
            rec[f"{seg}_h"] = rh[3 + vi[f"{seg}_for"]]
            rec[f"{seg}_a"] = ra[3 + vi[f"{seg}_for"]]
        out.append(rec)
    del by_date
    return pd.DataFrame(out)


def team_x(cols, off, de, is_home):
    means = COEFS["raw_means"]
    x = []
    for c in cols:
        if c == "is_home":
            x.append(1.0 if is_home else 0.0)
        else:
            src = off if c.startswith("o_") else de
            x.append(float(src.get(c[4:], means[c[4:]])))
    return x


def seg_matrix(sd: pd.DataFrame, seg: str):
    cols = COEFS["segments"][seg]["columns"]
    X, y = [], []
    for r in sd.itertuples():
        X.append(team_x(cols, r.fh, r.fa, True))
        y.append(getattr(r, f"{seg}_h"))
        X.append(team_x(cols, r.fa, r.fh, False))
        y.append(getattr(r, f"{seg}_a"))
    return np.array(X), np.array(y, dtype=float)


def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    m = Ridge(alpha=alpha).fit((X - mu) / sd, y)
    return lambda Z: np.maximum(m.predict((Z - mu) / sd), 0)


def shipped_predict(seg, X):
    s = COEFS["segments"][seg]
    z = (X - np.array(s["mean"])) / np.array(s["scale"])
    return np.maximum(s["intercept"] + z @ np.array(s["coef"]), 0)


# ---------------------------------------------------------------- metrics
def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics(kind, mu, sigma, actual, naive_mu, naive_sd, line=None, naive_rate=None):
    mu, actual = np.asarray(mu, float), np.asarray(actual, float)
    r = actual - mu
    lo, hi = phi((actual - 0.5 - mu) / sigma), phi((actual + 0.5 - mu) / sigma)
    nll = float(-np.mean(np.log(np.clip(hi - lo, EPS, 1))))
    lo_n, hi_n = (
        phi((actual - 0.5 - naive_mu) / naive_sd),
        phi((actual + 0.5 - naive_mu) / naive_sd),
    )
    out = {
        "n": len(actual),
        "mae": float(np.mean(np.abs(r))),
        "naive_mae": float(np.mean(np.abs(actual - naive_mu))),
        "nll": nll,
        "naive_nll": float(-np.mean(np.log(np.clip(hi_n - lo_n, EPS, 1)))),
        "one_sigma_coverage": float(np.mean(np.abs(r) <= sigma)),
        "probability_method": "normal_residual_continuity_conditional_no_push_v1",
    }
    # Accuracy event (judged): home win for margins, above the training mean otherwise.
    # The naive probability is the prior-period rate (never the test period's own rate).
    thr = 0.0 if kind == "margin" else naive_mu
    p = conditional_probabilities(mu, sigma, thr)
    y = (actual > thr).astype(float)
    ok = actual != thr
    prior_rate = naive_rate if naive_rate is not None else 0.5
    out["brier_basis"] = "home_win" if kind == "margin" else "above_training_mean"
    out["brier"] = float(np.mean((p[ok] - y[ok]) ** 2))
    out["naive_brier"] = float(np.mean((prior_rate - y[ok]) ** 2))
    out["ece"] = ece(p[ok], y[ok])
    if kind == "margin":
        w = actual != 0
        out["winner_pct"] = float(np.mean(np.sign(mu[w]) == np.sign(actual[w])))
        out["naive_winner_pct"] = float(np.mean(actual[w] > 0))  # always home
    # Market evidence (reported, not part of the accuracy gate): vs nflverse closing line.
    if line is not None:
        line = np.asarray(line, dtype=float)
        valid = np.isfinite(line)
        lp = conditional_probabilities(mu[valid], sigma, line[valid])
        ly = (actual[valid] > line[valid]).astype(float)
        lok = actual[valid] != line[valid]
        out["vs_close"] = {
            "brier": float(np.mean((lp[lok] - ly[lok]) ** 2)),
            "coin_brier": 0.25,
            "side_hit_pct": float(np.mean(
                (mu[valid][lok] > line[valid][lok]) == (actual[valid][lok] > line[valid][lok])
            )),
            "n": int(lok.sum()),
            "missing_line_count": int((~valid).sum()),
        }
    return out


def gate(res):
    t, r, h = res["tune_2018_2022"], res["holdout_2023_2025"], res["holdout_2026"]
    checks = {
        "recent_mae_beats_naive": r["mae"] < r["naive_mae"],
        "recent_nll_beats_naive": r["nll"] < r["naive_nll"],
        "recent_brier_not_worse_than_naive": r["brier"] <= r["naive_brier"] + 1e-9,
        "recent_not_worse_than_tune_mae": r["mae"] <= t["mae"] * 1.03,
        "recent_calibration_not_worse": r["ece"] <= max(t["ece"] + 0.02, 0.05),
        "holdout_2026_mae_beats_naive": h["mae"] < h["naive_mae"],
        "holdout_2026_nll_beats_naive": h["nll"] < h["naive_nll"],
        "holdout_2026_brier_not_worse_than_naive": h["brier"] <= h["naive_brier"] + 1e-9,
    }
    if "winner_pct" in r:
        checks["recent_winner_beats_naive"] = r["winner_pct"] > r["naive_winner_pct"]
        checks["holdout_2026_winner_beats_naive"] = h["winner_pct"] > h["naive_winner_pct"]
    return checks, all(checks.values())


# ---------------------------------------------------------------- main
def main() -> None:
    g = games()
    bt = pd.concat(
        [pd.read_csv(f"{BT_DIR}/bt_pregame_{s}.csv") for s in range(2017, 2026)]
        + [pd.read_csv(f"{BT26_DIR}/bt_pregame_2026.csv")],
        ignore_index=True,
    )[["game_id", "pred_margin", "pred_total"]]
    fg = g.merge(bt, on="game_id", how="inner")
    fg["pred_home"] = (fg.pred_total + fg.pred_margin) / 2
    fg["pred_away"] = (fg.pred_total - fg.pred_margin) / 2
    fg["act_margin"] = fg.home_score - fg.away_score
    fg["act_total"] = fg.home_score + fg.away_score
    rows = segment_rows()
    sd = seg_design(rows, g)
    out: dict = {"protocol": __doc__.split("Usage")[0].strip(), "targets": {}}

    def period_frames(df, seasons):
        return df[df.season.isin(seasons)]

    # ---- FG targets
    for target, (seg, kind) in TARGETS.items():
        if seg != "fg":
            continue
        mu_col = {
            "margin": "pred_margin",
            "total": "pred_total",
            "home": "pred_home",
            "away": "pred_away",
        }[kind]
        act_col = {
            "margin": "act_margin",
            "total": "act_total",
            "home": "home_score",
            "away": "away_score",
        }[kind]
        sig = card_sigma(seg, kind)
        res: dict = {"segment": "FG", "sigma_card": sig}
        tr = fg[fg.season <= 2022]
        resid = tr[act_col] - tr[mu_col]
        res["sigma_tuned_le_2022"] = float(resid.std())
        res["bias_le_2022"] = float(resid.mean())
        for label, seasons in (
            ("tune_2018_2022", TUNE),
            ("holdout_2023_2025", RECENT),
            ("holdout_2026", PRIMARY),
        ):
            te = period_frames(fg, seasons)
            prior = fg[fg.season < min(seasons)]
            line = None
            if kind == "margin":
                line = te.spread_line.to_numpy()  # nflverse: home expected margin
            elif kind == "total":
                line = te.total_line.to_numpy()
            pa_ = prior[act_col]
            rate = float((pa_ > (0 if kind == "margin" else pa_.mean())).mean())
            res[label] = metrics(
                kind, te[mu_col], sig, te[act_col], pa_.mean(), pa_.std(), line, rate
            )
        res["gate"], res["passed"] = gate(res)
        out["targets"][target] = res

    # ---- 1H/1Q targets (ridge refit walk-forward; shipped coefs for reference)
    for seg_key, seg in (("1h", "h1"), ("1q", "q1")):
        alpha = COEFS["segments"][seg]["alpha"]
        preds: dict[str, pd.DataFrame] = {}
        for label, seasons in (
            ("tune_2018_2022", TUNE),
            ("holdout_2023_2025", RECENT),
            ("holdout_2026", PRIMARY),
        ):
            parts = []
            fit_sets = (
                [(s, [s]) for s in seasons]
                if label == "tune_2018_2022"
                else [(2023, list(seasons))]
            )
            for cut, test_seasons in fit_sets:
                Xtr, ytr = seg_matrix(sd[sd.season < cut], seg)
                f = ridge_fit(Xtr, ytr, alpha)
                te = sd[sd.season.isin(test_seasons)]
                X, y = seg_matrix(te, seg)
                ph, pa = f(X[0::2]), f(X[1::2])
                sh_, sa_ = shipped_predict(seg, X[0::2]), shipped_predict(seg, X[1::2])
                parts.append(
                    pd.DataFrame(
                        {
                            "season": te.season.to_numpy(),
                            "ah": y[0::2],
                            "aa": y[1::2],
                            "ph": ph,
                            "pa": pa,
                            "sh": sh_,
                            "sa": sa_,
                        }
                    )
                )
            preds[label] = pd.concat(parts, ignore_index=True)
        allp = sd  # for naive means
        for target, (seg2, kind) in TARGETS.items():
            if seg2 != seg_key:
                continue
            sig = card_sigma(seg_key, kind)
            res = {"segment": seg_key.upper(), "sigma_card": sig}
            for label, seasons in (
                ("tune_2018_2022", TUNE),
                ("holdout_2023_2025", RECENT),
                ("holdout_2026", PRIMARY),
            ):
                p = preds[label]
                prior = allp[allp.season < min(seasons)]
                pah, paa = prior[f"{seg}_h"].astype(float), prior[f"{seg}_a"].astype(float)
                fn = {
                    "margin": (lambda d, a, b: d[a] - d[b], pah - paa),
                    "total": (lambda d, a, b: d[a] + d[b], pah + paa),
                    "home": (lambda d, a, b: d[a], pah),
                    "away": (lambda d, a, b: d[b], paa),
                }[kind]
                act = fn[0](p, "ah", "aa")
                nv = fn[1]
                rate = float((nv > (0 if kind == "margin" else nv.mean())).mean())
                res[label] = metrics(
                    kind, fn[0](p, "ph", "pa"), sig, act, nv.mean(), nv.std(), None, rate
                )
                res[label]["shipped_coefs"] = metrics(
                    kind, fn[0](p, "sh", "sa"), sig, act, nv.mean(), nv.std(), None, rate
                )
            res["gate"], res["passed"] = gate(res)
            # Shipped coefficients must also beat naive on the true holdout (2026).
            s26 = res["holdout_2026"]["shipped_coefs"]
            res["shipped_holdout_2026_beats_naive"] = bool(
                s26["mae"] < s26["naive_mae"] and s26["nll"] < s26["naive_nll"]
            )
            res["passed"] = bool(res["passed"] and res["shipped_holdout_2026_beats_naive"])
            out["targets"][target] = res
    out["passed"] = sorted(t for t, r in out["targets"].items() if r["passed"])
    out["failed"] = sorted(t for t, r in out["targets"].items() if not r["passed"])
    Path(OUT).write_text(json.dumps(out, indent=1))
    for t, r in out["targets"].items():
        h, n = r["holdout_2023_2025"], r["holdout_2026"]
        parts = [
            f"{t:22s} pass={r['passed']!s:5s}",
            f"23-25 mae {h['mae']:.2f}/{h['naive_mae']:.2f}",
            f"nll {h['nll']:.3f}/{h['naive_nll']:.3f}",
            f"brier {h['brier']:.4f}/{h['naive_brier']:.4f} ece {h['ece']:.3f}",
            f"| 26 n={n['n']} mae {n['mae']:.2f}/{n['naive_mae']:.2f}",
            f"nll {n['nll']:.3f}/{n['naive_nll']:.3f}",
            f"brier {n['brier']:.4f}/{n['naive_brier']:.4f}",
        ]
        if "winner_pct" in h:
            parts.append(f"win {h['winner_pct']:.3f}/{n['winner_pct']:.3f}")
            parts.append(f"(naive {h['naive_winner_pct']:.3f}/{n['naive_winner_pct']:.3f})")
        if "vs_close" in h:
            hc, nc = h["vs_close"], n["vs_close"]
            parts.append(f"close {hc['brier']:.4f}/{nc['brier']:.4f}")
            parts.append(f"hit {hc['side_hit_pct']:.3f}/{nc['side_hit_pct']:.3f}")
        parts.append("fails: " + ",".join(k for k, v in r["gate"].items() if not v))
        print(" ".join(parts))


if __name__ == "__main__":
    main()
