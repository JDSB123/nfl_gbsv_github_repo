"""Round-2 model fixes: four pre-registered decision rules (2026-11-29).

docs/decisions/ADR_MODEL_FIXES_ROUND2.md. Each rule below was committed (this module and its
JSON spec, docs/evaluation/model_fixes_2026-11-29/rules.json = ``RULES_SPEC``) before the
2023-25 test seasons were scored with it. The test result never feeds back into a training
estimate. Rules 1 and 4 decide on training-season out-of-fold rows only; rules 2 and 3 are
holdout gates whose pass/fail criterion is fixed here, before the one-time test.

1. ``qb_stack`` (``stats_qb_adjust`` MARGIN_STACK, then TOTAL_STACK). Candidates: the committed
   stack, the base projection with no stack (``drop``), and an OLS refit on out-of-fold joint
   bases (``refit_oof``). Scored by MAE on walk-forward out-of-fold training rows; a stack is
   served instead of the bare base only if it beats ``drop`` by more than ``Z_CRIT`` standard
   errors (paired, per game; SE = max(iid, (season, week) cluster)).
2. ``segment_shares`` (1H/1Q home/away shares in ``SEGMENT_PARAMS``). Candidate: ratio-of-means
   shares on train seasons 2016-22 against the served FG projection after rule 1; SDs and rho
   unchanged. Adopted per segment unless, on 2023-25, the discrete-Normal NLL of any of
   home/away/margin/total gets worse by more than ``Z_CRIT`` SE, or |margin bias| gets worse
   by more than ``Z_CRIT`` SE.
3. ``segment_ml_outcome_calibration`` (1H/1Q moneyline stats-only probability). Slope-only
   Platt on the production analytic logit, fit on walk-forward out-of-fold segment-ridge
   predictions 2017-22 and shrunk with the ``calibration_shrink`` positive-part rule. Adopted
   per segment only if the 2023-25 log loss beats the committed (spread-reuse) slope by more
   than ``Z_CRIT`` SE. Edges stay withheld either way; this is a display probability.
4. ``fg_moneyline_market`` (FG moneyline value probability). Slope-only market-relative
   logistic ``P(home win) = sigmoid(logit(p_close) + a * (logit(p_model) - logit(p_close)))``
   on out-of-fold training rows, shrunk with the same positive-part rule as
   ``ADR_CALIBRATION_SHRINK``. ``a = 1`` is what production served before (value = raw Normal);
   ``a = 0`` is the market.

The rules score the frozen pre-round-2 values in ``PRE_ROUND2``, never the live production
constants, so a rerun after production changes reproduces the same numbers.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models import calibration_shrink as cs
from gbsv_nfl.models import qb_adjust_refit, segment_params_refit
from gbsv_nfl.pipeline.board_pricing import cover_probs

RULES_ID = "model_fixes_round2_v1_2026_11_29"
Z_CRIT = cs.Z_CRIT
P_CLIP = 1e-4  # ``board_preview_segments.calibrated_signal`` clamp
TRAIN_SEASONS: tuple[int, ...] = tuple(range(2016, 2023))
TEST_SEASONS: tuple[int, ...] = (2023, 2024, 2025)
FG_SIGMA_MARGIN = 11.75  # ``board_pricing.FG_SIGMA_MARGIN`` (``CAL_COVER["sd"]``)
FG_SIGMA_TOTAL = 13.5  # ``CAL_OVER["sd"]``

# Values production served before round 2 (rollback values). Frozen here on purpose.
PRE_ROUND2: dict[str, Any] = {
    "MARGIN_STACK": {"intercept": 0.644964, "margin": 0.954268, "qb_diff": 6.230461},
    "TOTAL_STACK": {
        "intercept": 26.882434,
        "total": 0.406899,
        "qb_sum": 9.836012,
        "backup_sum": -2.159153,
    },
    # SEGMENT_PARAMS[seg] = (home share, away share, home sd, away sd, rho)
    "SEGMENT_PARAMS": {
        "1h": (0.5244, 0.4866, 6.901, 6.727, -0.149),
        "1q": (0.2052, 0.1861, 4.450, 4.221, -0.164),
        "fg": (1.0, 1.0, 9.466, 9.285, 0.051),
    },
    # SEGMENT_CALIBRATION[(seg, "moneyline")][0] (Monte Carlo slope; reuses the spread slope)
    "SEGMENT_ML_MC_SLOPE": {"1h": 0.0601, "1q": 0.1569},
    "SEGMENT_ML_MC_TO_ANALYTIC_BETA": {"1h": 0.9909, "1q": 1.0194},
    # FG moneyline value probability = raw Normal(public margin, 11.75): a = 1 in rule 4's form.
    "FG_ML_MARKET_SLOPE": 1.0,
}
DROP_MARGIN_STACK: dict[str, float] = {"intercept": 0.0, "margin": 1.0, "qb_diff": 0.0}
DROP_TOTAL_STACK: dict[str, float] = {
    "intercept": 0.0,
    "total": 1.0,
    "qb_sum": 0.0,
    "backup_sum": 0.0,
}
# Production segment-ridge hyperparameters (``segment_score_coefs``).
SEGMENT_RIDGE: dict[str, Any] = {"halflife_games": 6.0, "alpha": {"h1": 100.0, "q1": 1000.0}}
SEGMENT_RIDGE_KEY = {"1h": "h1", "1q": "q1"}
ML_FOLDS: tuple[int, ...] = tuple(range(2017, 2023))
ML_HOLDOUT_TRAIN: tuple[int, ...] = tuple(range(2015, 2023))

RULES_SPEC: dict[str, Any] = {
    "id": RULES_ID,
    "adr": "docs/decisions/ADR_MODEL_FIXES_ROUND2.md",
    "committed_before_test_scoring": True,
    "z_crit": Z_CRIT,
    "standard_error": "max(iid paired SE, cluster-robust SE by (season, week) with G/(G-1))",
    "train_seasons": list(TRAIN_SEASONS),
    "test_seasons": list(TEST_SEASONS),
    "inputs": "pregame FG replay bt_pregame_2016..2025, nflverse games.csv, nflverse pbp "
    "2015-2025 (1H/1Q outcomes, segment-ridge features); closing lines and prices define "
    "events and benchmarks only, never model inputs",
    "pre_round2_values": {
        "MARGIN_STACK": PRE_ROUND2["MARGIN_STACK"],
        "TOTAL_STACK": PRE_ROUND2["TOTAL_STACK"],
        "SEGMENT_PARAMS": {k: list(v) for k, v in PRE_ROUND2["SEGMENT_PARAMS"].items()},
        "SEGMENT_ML_MC_SLOPE": PRE_ROUND2["SEGMENT_ML_MC_SLOPE"],
        "SEGMENT_ML_MC_TO_ANALYTIC_BETA": PRE_ROUND2["SEGMENT_ML_MC_TO_ANALYTIC_BETA"],
        "FG_ML_MARKET_SLOPE": PRE_ROUND2["FG_ML_MARKET_SLOPE"],
    },
    "rules": {
        "qb_stack": {
            "order": 1,
            "targets": ["stats_qb_adjust.MARGIN_STACK", "stats_qb_adjust.TOTAL_STACK"],
            "candidates": {
                "committed": "PRE_ROUND2 stack",
                "drop": "serve the base projection (margin: stacked; total: v3_total)",
                "refit_oof": "OLS with intercept on out-of-fold joint bases (joint_refit.refit)",
            },
            "training_rows": {
                "margin": "nested walk-forward stacked margin cal_stacked, seasons 2019-22",
                "total": "out-of-fold v3 total oof_total, seasons 2018-22",
            },
            "evaluation": "MAE vs the final result/total on the out-of-fold seasons after the "
            "first (margin 2020-22, total 2019-22); refit_oof scored walk-forward (season Y "
            "fit on out-of-fold rows of earlier seasons only)",
            "decision": "a candidate K in {committed, refit_oof} qualifies if mean(|err_K| - "
            "|err_drop|) + z_crit * se < 0; none qualifies -> drop; otherwise the qualifying "
            "candidate with the lower MAE (tie -> committed)",
            "served": "drop -> identity stack; committed -> PRE_ROUND2; refit_oof -> OLS on all "
            "out-of-fold rows (margin 2019-22, total 2018-22)",
            "test": "2023-25 once: MAE of each candidate on the replayed committed base "
            "(production's base); report only",
        },
        "segment_shares": {
            "order": 2,
            "targets": ["board_preview_segments.SEGMENT_PARAMS 1h/1q shares"],
            "projection": "served FG projection after rule 1 on the pregame replay; "
            "home = (total + margin) / 2, away = (total - margin) / 2",
            "candidate": "ratio-of-means shares per side on train seasons 2016-22; residual SDs "
            "and rho stay at PRE_ROUND2",
            "test": "2023-25 once, per segment: paired discrete-Normal NLL (candidate - "
            "committed) for home, away, margin, total; margin bias (actual - mean)",
            "decision": "adopt a segment's candidate shares unless any paired NLL diff > "
            "z_crit * se, or |margin bias candidate| > |margin bias committed| + z_crit * "
            "se(margin bias candidate)",
            "served": "adopted -> candidate shares rounded to 4 dp; else PRE_ROUND2 shares",
        },
        "segment_ml_outcome_calibration": {
            "order": 3,
            "targets": ["board_preview_segments 1h/1q moneyline stats-only probability"],
            "p_raw": "production analytic P(home leads | not tied) = cover_probs(pred_home - "
            "pred_away, sigma_margin(PRE_ROUND2 SDs), 0.0) from the segment ridge "
            "(halflife 6, alpha h1 100 / q1 1000)",
            "training_rows": "walk-forward out-of-fold ridge predictions 2017-22 (season S fit "
            "on 2015..S-1); ties excluded",
            "estimate": "slope-only sigmoid(a * logit(p_raw)); a* = calibration_shrink "
            "positive-part shrink of a_hat with se = max(Fisher, (season, week) cluster)",
            "test": "2023-25 once with the ridge fit on 2015-22: paired per-game log loss of "
            "sigmoid(a* logit p) minus the committed sigmoid(a_mc * beta * logit p)",
            "decision": "adopt per segment iff mean diff + z_crit * se < 0",
            "served": "adopted -> analytic slope a* (rounded 4 dp) for the stats-only "
            "probability only; the market-combination slope and the 1H/1Q edge gate are "
            "unchanged",
        },
        "fg_moneyline_market": {
            "order": 4,
            "targets": ["FG moneyline value probability and edge"],
            "p_model": "Normal(served margin after rule 1, 11.75) home win probability",
            "p_close": "two-way no-vig of nflverse home_moneyline / away_moneyline",
            "training_rows": "out-of-fold rows with cal_stacked (2019-22); ties and games "
            "without both moneylines excluded",
            "estimate": "P(home win) = sigmoid(logit(p_close) + a * (logit(p_model) - "
            "logit(p_close))) by MLE; se = max(Fisher, (season, week) cluster); a* = "
            "max(0, a_hat) * max(0, 1 - (z_crit * se / a_hat)^2)",
            "served": "a* (rounded 5 dp); a* = 0 -> value probability = market no-vig, edge 0, "
            "fire 1, NO_SIGNAL_BEYOND_MARKET",
            "test": "2023-25 once: log loss/Brier of market, raw model (a = 1, the pre-round-2 "
            "value) and a*; games at edge >= 0.02 / 0.03, hit rate and flat ROI at the close",
        },
    },
}


# --- shared -------------------------------------------------------------------------------


def mean_se_raw(diff: Any, clusters: Sequence[Hashable]) -> dict[str, float | int]:
    """Mean of per-game differences with iid and (season, week) cluster SEs; ``se`` = max.

    Full precision: every rule decision reads these values. Round only for output
    (``rounded_stats`` / ``mean_se``).
    """
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n < 2 or len(clusters) != n:
        raise ValueError("need at least two rows and one cluster label per row")
    mean = float(np.mean(d))
    se_iid = float(np.std(d, ddof=1) / math.sqrt(n))
    sums = pd.Series(d - mean).groupby(pd.Series(list(clusters))).sum().to_numpy(dtype=float)
    g = len(sums)
    se_c = math.sqrt(float(np.sum(sums**2)) * g / (g - 1)) / n if g > 1 else math.inf
    return {
        "mean": mean,
        "se_iid": se_iid,
        "se_cluster": se_c,
        "se": max(se_iid, se_c),
        "n": n,
        "n_clusters": g,
    }


def rounded_stats(stats: Mapping[str, float | int], digits: int = 5) -> dict[str, float | int]:
    """Serialization copy of ``mean_se_raw`` output (counts unchanged)."""
    return {k: v if isinstance(v, int) else round(float(v), digits) for k, v in stats.items()}


def mean_se(diff: Any, clusters: Sequence[Hashable]) -> dict[str, float | int]:
    """Rounded ``mean_se_raw`` for reports only; never used for a decision."""
    return rounded_stats(mean_se_raw(diff, clusters))


def worse_beyond_noise(stats: Mapping[str, float | int], z: float = Z_CRIT) -> bool:
    """``mean > z * se`` on full-precision statistics."""
    return float(stats["mean"]) > z * float(stats["se"])


def better_beyond_noise(stats: Mapping[str, float | int], z: float = Z_CRIT) -> bool:
    """``mean + z * se < 0`` on full-precision statistics."""
    return float(stats["mean"]) + z * float(stats["se"]) < 0


def _clusters(frame: pd.DataFrame) -> list[tuple[int, int]]:
    return list(zip(frame["season"].astype(int), frame["week"].astype(int), strict=True))


def _logit(p: Any) -> np.ndarray[Any, Any]:
    q = np.clip(np.asarray(p, dtype=float), P_CLIP, 1 - P_CLIP)
    out: np.ndarray[Any, Any] = np.log(q / (1 - q))
    return out


def _sigmoid(z: Any) -> np.ndarray[Any, Any]:
    out: np.ndarray[Any, Any] = 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))
    return out


def _ll(p: Any, y: Any) -> np.ndarray[Any, Any]:
    q = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    yy = np.asarray(y, dtype=float)
    out: np.ndarray[Any, Any] = -(yy * np.log(q) + (1 - yy) * np.log(1 - q))
    return out


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


# --- rule 1: QB stacks --------------------------------------------------------------------


def margin_inputs(base: str) -> dict[str, str]:
    return {"margin": base, "qb_diff": "qbadj_qb_value_diff"}


def total_inputs(base: str) -> dict[str, str]:
    return {"total": base, "qb_sum": "qbadj_qb_value_sum", "backup_sum": "qbadj_backup_sum"}


_KIND: dict[str, dict[str, Any]] = {
    "margin": {
        "oof_base": "cal_stacked",
        "test_base": "stacked",
        "target": "result",
        "close": "spread_line",
        "inputs": margin_inputs,
        "committed": "MARGIN_STACK",
        "drop": DROP_MARGIN_STACK,
    },
    "total": {
        "oof_base": "oof_total",
        "test_base": "v3_total",
        "target": "total",
        "close": "total_line",
        "inputs": total_inputs,
        "committed": "TOTAL_STACK",
        "drop": DROP_TOTAL_STACK,
    },
}


def fixed_stacks(
    kind: str, committed: Mapping[str, float] | None = None
) -> dict[str, dict[str, float]]:
    """``committed`` (default: the frozen PRE_ROUND2 stack) and ``drop``."""
    spec = _KIND[kind]
    base = PRE_ROUND2[spec["committed"]] if committed is None else committed
    return {"committed": dict(base), "drop": dict(spec["drop"])}


def qb_stack_rule(
    oof: pd.DataFrame,
    kind: str,
    *,
    test_seasons: Sequence[int] = TEST_SEASONS,
    committed: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Rule 1 on out-of-fold training rows (no test season may be present).

    ``test_seasons`` / ``committed`` default to the round-2 protocol; the scheduled refit
    (``refit_job``) passes its own holdout seasons and the active stack.
    """
    spec = _KIND[kind]
    base, target = spec["oof_base"], spec["target"]
    rows = oof[oof[base].notna()].reset_index(drop=True)
    if set(oof["season"].astype(int)) & set(test_seasons):
        raise ValueError("out-of-fold rows include test seasons")
    seasons = sorted(int(s) for s in rows["season"].unique())
    if len(seasons) < 2:
        raise ValueError("need at least two out-of-fold seasons")
    inputs = spec["inputs"](base)
    refit_pred = np.full(len(rows), np.nan)
    for season in seasons[1:]:
        fit_rows = rows[rows["season"] < season]
        score = (rows["season"] == season).to_numpy()
        fit = qb_adjust_refit.fit_ols(fit_rows, inputs, target)
        refit_pred[score] = qb_adjust_refit.apply(fit, rows[score], inputs)
    ev = rows["season"].isin(seasons[1:]).to_numpy()
    scored = rows[ev]
    actual = scored[target].to_numpy(dtype=float)
    preds = {
        name: qb_adjust_refit.apply(s, scored, inputs)
        for name, s in fixed_stacks(kind, committed).items()
    }
    preds["refit_oof"] = refit_pred[ev]
    err = {k: np.abs(np.asarray(v, dtype=float) - actual) for k, v in preds.items()}
    clusters = _clusters(scored)
    # Decisions use full-precision statistics; only the published copies are rounded.
    paired = {k: mean_se_raw(err[k] - err["drop"], clusters) for k in ("committed", "refit_oof")}
    qualifies = {k: better_beyond_noise(p) for k, p in paired.items()}
    mae_raw = {k: float(np.mean(e)) for k, e in err.items()}
    q = [k for k in ("committed", "refit_oof") if qualifies[k]]
    chosen = "drop" if not q else min(q, key=lambda k: (mae_raw[k], k != "committed"))
    mae = {k: _r(v, 4) for k, v in mae_raw.items()}
    paired_out = {k: rounded_stats(p) for k, p in paired.items()}
    final_refit = qb_adjust_refit.fit_ols(rows, inputs, target)
    served = {**fixed_stacks(kind, committed), "refit_oof": final_refit}[chosen]
    return {
        "kind": kind,
        "training_rows": {
            "base": base,
            "seasons": seasons,
            "n_games": len(rows),
            "evaluation_seasons": seasons[1:],
            "n_evaluation_games": int(ev.sum()),
        },
        "training_mae": mae,
        "paired_mae_diff_vs_drop": paired_out,
        "qualifies": qualifies,
        "chosen": chosen,
        "refit_oof_stack_all_rows": qb_adjust_refit.rounded(final_refit),
        "served_stack": qb_adjust_refit.rounded(served),
    }


def score_qb_stacks(
    test: pd.DataFrame, kind: str, stacks: Mapping[str, Mapping[str, float]], base: str
) -> dict[str, Any]:
    """MAE of each stack on the test rows (base column ``base``) and paired diffs vs drop and
    vs committed; the close's own MAE for reference."""
    spec = _KIND[kind]
    inputs = spec["inputs"](base)
    actual = test[spec["target"]].to_numpy(dtype=float)
    err = {k: np.abs(qb_adjust_refit.apply(s, test, inputs) - actual) for k, s in stacks.items()}
    clusters = _clusters(test)
    close = test[spec["close"]].to_numpy(dtype=float)
    have = ~np.isnan(close)
    out: dict[str, Any] = {
        "n_games": len(test),
        "base": base,
        "mae": {k: _r(float(np.mean(e))) for k, e in err.items()},
        "close_mae": _r(float(np.mean(np.abs(close[have] - actual[have])))) if have.any() else None,
        "close_n_games": int(have.sum()),
    }
    for ref in ("drop", "committed"):
        if ref in err:
            out[f"paired_mae_diff_vs_{ref}"] = {
                k: mean_se(e - err[ref], clusters) for k, e in err.items() if k != ref
            }
    return out


# --- report-only sensitivity (added after the rule's result; never part of a decision) ------

_TEAM_ALIASES = {"SD": "LAC", "OAK": "LV", "STL": "LA"}


def qb_change_flags(replay: pd.DataFrame) -> pd.DataFrame:
    """Per game: did either team's pregame QB differ from what the replay recorded before?

    Criteria (any one marks the game): the production QB-change flags ``f_qb_h`` / ``f_qb_a``
    are non-zero; the backup flag ``qbadj_backup_sum`` > 0; the starter name differs from that
    team's previous game in the replay (teams from ``game_id`` = season_week_away_home, with
    relocation aliases); a QB override was recorded. A team's first replay game has no
    previous starter (not a change by the name criterion).
    """
    cols = ["game_id", "season", "week", "qb_home", "qb_away"]
    rows = replay.loc[:, cols].copy()
    parts = rows["game_id"].astype(str).str.split("_")
    rows["away"] = parts.str[2].map(lambda t: _TEAM_ALIASES.get(t, t))
    rows["home"] = parts.str[3].map(lambda t: _TEAM_ALIASES.get(t, t))
    rows = rows.sort_values(["season", "week", "game_id"])
    last: dict[str, str] = {}
    changed: dict[str, bool] = {}
    for g in rows.itertuples(index=False):
        flag = False
        for team, qb in ((g.home, g.qb_home), (g.away, g.qb_away)):
            name = "" if pd.isna(qb) else str(qb)
            if team in last and name != last[team]:
                flag = True
            last[team] = name
        changed[str(g.game_id)] = flag
    out = pd.DataFrame({"game_id": replay["game_id"].astype(str)})
    out["name_change"] = out["game_id"].map(changed).astype(bool)
    flags = replay["f_qb_h"].fillna(0) != 0
    flags = flags | (replay["f_qb_a"].fillna(0) != 0)
    out["production_qb_flag"] = np.asarray(flags, dtype=bool)
    out["backup"] = np.asarray(replay["qbadj_backup_sum"].fillna(0) > 0, dtype=bool)
    override = replay.get("qb_override")
    out["override"] = (
        np.zeros(len(replay), dtype=bool)
        if override is None
        else np.asarray(override.fillna("").astype(str).str.strip() != "", dtype=bool)
    )
    out["qb_change"] = out[["name_change", "production_qb_flag", "backup", "override"]].any(axis=1)
    return out


def qb_change_sensitivity(
    rows: pd.DataFrame, kind: str, base: str, change: pd.Series
) -> dict[str, Any]:
    """Report only: paired MAE (committed - drop) per QB-change subgroup, and for the margin the
    mean |served margin - close| per subgroup under each stack."""
    spec = _KIND[kind]
    inputs = spec["inputs"](base)
    flag = rows["game_id"].astype(str).map(change).fillna(False).astype(bool).to_numpy()
    actual = rows[spec["target"]].to_numpy(dtype=float)
    stacks = fixed_stacks(kind)
    pred = {
        k: np.asarray(qb_adjust_refit.apply(s, rows, inputs), dtype=float)
        for k, s in stacks.items()
    }
    out: dict[str, Any] = {"base": base}
    for label, mask in (("qb_change", flag), ("no_qb_change", ~flag)):
        sub = rows[mask]
        d = np.abs(pred["committed"][mask] - actual[mask]) - np.abs(
            pred["drop"][mask] - actual[mask]
        )
        block: dict[str, Any] = {
            "n_games": int(mask.sum()),
            "mae_drop": _r(float(np.mean(np.abs(pred["drop"][mask] - actual[mask])))),
            "mae_committed": _r(float(np.mean(np.abs(pred["committed"][mask] - actual[mask])))),
            "paired_mae_committed_minus_drop": mean_se(d, _clusters(sub)),
        }
        close = rows[spec["close"]].to_numpy(dtype=float)[mask]
        have = ~np.isnan(close)
        block["mean_abs_served_minus_close"] = {
            k: _r(float(np.mean(np.abs(p[mask][have] - close[have])))) for k, p in pred.items()
        }
        out[label] = block
    return out


def served_projection(
    frame: pd.DataFrame,
    margin_stack: Mapping[str, float],
    total_stack: Mapping[str, float],
    *,
    margin_base: str = "stacked",
    total_base: str = "v3_total",
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """(margin, total) production would serve with these stacks (total_recal offset is 0 under
    the current QB identity, as in the replay)."""
    m = qb_adjust_refit.apply(margin_stack, frame, margin_inputs(margin_base))
    t = qb_adjust_refit.apply(total_stack, frame, total_inputs(total_base))
    return np.asarray(m, dtype=float), np.asarray(t, dtype=float)


def shrink_recheck(
    oof: pd.DataFrame, margin_stack: Mapping[str, float], total_stack: Mapping[str, float]
) -> dict[str, Any]:
    """ADR_CALIBRATION_SHRINK's FG cover and over estimates re-run with the stacks served after
    rule 1 (training rows only; the shrink rule's re-entry condition)."""
    rows = oof[oof["cal_stacked"].notna()]
    margin = qb_adjust_refit.apply(margin_stack, rows, margin_inputs("cal_stacked"))
    cover = cs._side_sample(rows, np.asarray(margin), "spread_line", "result", FG_SIGMA_MARGIN)
    total = qb_adjust_refit.apply(total_stack, oof, total_inputs("oof_total"))
    over = cs._side_sample(oof, np.asarray(total), "total_line", "total", FG_SIGMA_TOTAL)
    return {
        "fg_cover": cs.estimate(cover, "fg_cover").as_dict(),
        "fg_over": cs.estimate(over, "fg_over").as_dict(),
    }


# --- rule 2: segment shares ---------------------------------------------------------------

SHARE_SEGMENTS: tuple[str, ...] = ("1h", "1q")
_SEG_COL = {"1h": "h1", "1q": "q1", "fg": "fg"}
_OUTCOMES = ("home", "away", "margin", "total")


def candidate_shares(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Ratio-of-means home/away shares on the train rows (``segment_params_refit`` frame)."""
    if set(train["season"].astype(int)) & set(TEST_SEASONS):
        raise ValueError("share candidates must be fit on train seasons only")
    fitted = segment_params_refit.fit_params(train)
    return {seg: (float(fitted[seg][0]), float(fitted[seg][1])) for seg in SHARE_SEGMENTS}


def with_shares(shares: Mapping[str, Sequence[float]]) -> dict[str, tuple[float, ...]]:
    """PRE_ROUND2 SEGMENT_PARAMS with the given 1h/1q shares (SDs and rho unchanged)."""
    out: dict[str, tuple[float, ...]] = {
        k: tuple(v) for k, v in PRE_ROUND2["SEGMENT_PARAMS"].items()
    }
    for seg, (kh, ka) in shares.items():
        out[seg] = (float(kh), float(ka), *out[seg][2:])
    return out


def _segment_outcomes(
    frame: pd.DataFrame, seg: str, params: Sequence[float]
) -> dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], float]]:
    kh, ka, sh, sa, _rho = params
    sig = segment_params_refit.sigmas((kh, ka, sh, sa, _rho))
    col = _SEG_COL[seg]
    yh = frame[f"{col}_h"].to_numpy(dtype=float)
    ya = frame[f"{col}_a"].to_numpy(dtype=float)
    mh = kh * frame["pred_home"].to_numpy(dtype=float)
    ma = ka * frame["pred_away"].to_numpy(dtype=float)
    return {
        "home": (yh, mh, sh),
        "away": (ya, ma, sa),
        "margin": (yh - ya, mh - ma, sig["margin"]),
        "total": (yh + ya, mh + ma, sig["total"]),
    }


def score_shares(
    test: pd.DataFrame,
    candidate: Mapping[str, Sequence[float]],
    committed: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Rule 2's one-time test and decision, per segment."""
    if set(test["season"].astype(int)) - set(TEST_SEASONS):
        raise ValueError("share test rows must be test seasons")
    clusters = _clusters(test)
    out: dict[str, Any] = {"n_games": len(test)}
    for seg in SHARE_SEGMENTS:
        cand = _segment_outcomes(test, seg, candidate[seg])
        comm = _segment_outcomes(test, seg, committed[seg])
        block: dict[str, Any] = {"nll_paired_candidate_minus_committed": {}, "bias": {}}
        worse_nll = []
        for name in _OUTCOMES:
            yc, mc, sc = cand[name]
            _, mr, sr = comm[name]
            d = segment_params_refit._game_nll(yc, mc, sc) - segment_params_refit._game_nll(
                yc, mr, sr
            )
            p = mean_se_raw(d, clusters)
            block["nll_paired_candidate_minus_committed"][name] = rounded_stats(p)
            if worse_beyond_noise(p):
                worse_nll.append(name)
            block["bias"][name] = {
                "candidate": _r(float(np.mean(yc - mc))),
                "committed": _r(float(np.mean(yc - mr))),
                "mae_candidate": _r(float(np.mean(np.abs(yc - mc)))),
                "mae_committed": _r(float(np.mean(np.abs(yc - mr)))),
            }
        y, m_cand, _ = cand["margin"]
        _, m_comm, _ = comm["margin"]
        resid = y - m_cand
        bias_se = float(mean_se_raw(resid, clusters)["se"])
        b_cand, b_comm = abs(float(np.mean(resid))), abs(float(np.mean(y - m_comm)))
        bias_worse = b_cand > b_comm + Z_CRIT * bias_se
        block["margin_bias_check"] = {
            "abs_bias_candidate": _r(b_cand),
            "abs_bias_committed": _r(b_comm),
            "se_bias_candidate": _r(bias_se, 5),
            "worse_beyond_noise": bias_worse,
        }
        block["nll_worse_beyond_noise"] = worse_nll
        block["adopt"] = not worse_nll and not bias_worse
        out[seg] = block
    return out


# --- rule 3: 1H/1Q moneyline outcome calibration -------------------------------------------


def segment_margin_sigma(seg: str, params: Sequence[float] | None = None) -> float:
    """Margin SD of ``params`` (default: the frozen PRE_ROUND2 SEGMENT_PARAMS)."""
    _, _, sh, sa, rho = PRE_ROUND2["SEGMENT_PARAMS"][seg] if params is None else params
    return math.sqrt(sh * sh + sa * sa - 2 * rho * sh * sa)


def ml_p_raw(
    margin_pred: Iterable[float], seg: str, params: Sequence[float] | None = None
) -> np.ndarray[Any, Any]:
    """Production analytic ``P(home leads | not tied)`` (``board_preview_segments._block``)."""
    sigma = segment_margin_sigma(seg, params)
    return np.array([cover_probs(float(m), sigma, 0.0)[0] for m in margin_pred], dtype=float)


def committed_ml_prob(p_raw: Any, seg: str) -> np.ndarray[Any, Any]:
    """Pre-round-2 stats-only probability: ``sigmoid(a_mc * beta * logit(p_raw))``."""
    slope = (
        PRE_ROUND2["SEGMENT_ML_MC_SLOPE"][seg] * PRE_ROUND2["SEGMENT_ML_MC_TO_ANALYTIC_BETA"][seg]
    )
    return _sigmoid(slope * _logit(p_raw))


def ml_sample(
    game_ids: Any,
    seasons: Any,
    weeks: Any,
    pred_home: Any,
    pred_away: Any,
    y_home: Any,
    y_away: Any,
    seg: str,
    params: Sequence[float] | None = None,
) -> pd.DataFrame:
    """One row per untied game: ``x = logit(p_raw)``, ``won`` = home led at segment end.
    ``params``: the SEGMENT_PARAMS row whose margin SD prices it (default PRE_ROUND2)."""
    ph, pa = np.asarray(pred_home, dtype=float), np.asarray(pred_away, dtype=float)
    yh, ya = np.asarray(y_home, dtype=float), np.asarray(y_away, dtype=float)
    keep = yh != ya
    p_raw = ml_p_raw(ph[keep] - pa[keep], seg, params)
    return pd.DataFrame(
        {
            "game_id": np.asarray(game_ids, dtype=object)[keep],
            "season": np.asarray(seasons, dtype=int)[keep],
            "week": np.asarray(weeks, dtype=int)[keep],
            "p_raw": p_raw,
            "x": _logit(p_raw),
            "won": (yh[keep] > ya[keep]).astype(float),
        }
    )


def ml_outcome_estimate(
    sample: pd.DataFrame, seg: str, *, test_seasons: Sequence[int] = TEST_SEASONS
) -> cs.SlopeEstimate:
    """Rule 3's training estimate (full precision; ``.as_dict()`` rounds for output).

    ``calibration_shrink.estimate`` uses an undamped Newton fit; the score at its estimate is
    checked here and anything that is not a stationary point is refused.
    """
    if set(sample["season"].astype(int)) & set(test_seasons):
        raise ValueError("the outcome slope must be estimated on training seasons only")
    est = cs.estimate(sample, f"{seg}_moneyline_outcome")
    x = sample["x"].to_numpy(dtype=float)
    score = float(np.sum((sample["won"].to_numpy(dtype=float) - _sigmoid(est.a_hat * x)) * x))
    if not math.isfinite(est.a_hat) or abs(score) > 1e-6 * max(1.0, float(np.sum(x * x))):
        raise ValueError(f"{seg} outcome slope fit did not converge (score {score:.3g})")
    return est


def score_ml_calibration(test: pd.DataFrame, seg: str, slope: float) -> dict[str, Any]:
    """Rule 3's one-time test: candidate ``sigmoid(slope * x)`` vs committed, per game."""
    x = test["x"].to_numpy(dtype=float)
    y = test["won"].to_numpy(dtype=float)
    p_raw = test["p_raw"].to_numpy(dtype=float)
    cand = _sigmoid(slope * x)
    comm = committed_ml_prob(p_raw, seg)
    clusters = _clusters(test)
    paired = mean_se_raw(_ll(cand, y) - _ll(comm, y), clusters)
    return {
        "n_games": len(test),
        "base_rate_home_leads": _r(float(np.mean(y))),
        "log_loss": {
            "coin": _r(math.log(2), 5),
            "raw_analytic": _r(float(np.mean(_ll(p_raw, y))), 5),
            "committed_spread_reuse": _r(float(np.mean(_ll(comm, y))), 5),
            "candidate": _r(float(np.mean(_ll(cand, y))), 5),
        },
        "brier": {
            "raw_analytic": _r(float(np.mean((p_raw - y) ** 2)), 5),
            "committed_spread_reuse": _r(float(np.mean((comm - y) ** 2)), 5),
            "candidate": _r(float(np.mean((cand - y) ** 2)), 5),
        },
        "paired_log_loss_candidate_minus_committed": rounded_stats(paired),
        "adopt": better_beyond_noise(paired),
    }


# --- rule 4: FG moneyline vs the market -----------------------------------------------------


def _offset_loglik(a: float, xs: Any, off: Any, y: Any) -> float:
    z = off + a * xs
    return float(np.sum(y * z - np.logaddexp(0.0, z)))


def fit_offset_slope(x: Any, offset: Any, won: Any, *, max_iter: int = 200) -> float:
    """MLE of ``a`` in ``P(won) = sigmoid(offset + a * x)``.

    Damped Newton: each step is halved until the log likelihood does not decrease (a
    gradient step stands in when the curvature vanishes). Raises when the score does not
    reach 0, e.g. when the likelihood has no finite maximum (separable data).
    """
    xs = np.asarray(x, dtype=float)
    off = np.asarray(offset, dtype=float)
    y = np.asarray(won, dtype=float)
    if len(xs) == 0 or not np.any(xs):
        raise ValueError("need at least one non-zero x")
    scale = max(1.0, float(np.sum(xs * xs)))
    a = 0.0
    ll = _offset_loglik(a, xs, off, y)
    for _ in range(max_iter):
        p = _sigmoid(off + a * xs)
        grad = float(np.sum((y - p) * xs))
        if abs(grad) <= 1e-10 * scale:
            if float(np.max(np.abs(off + a * xs))) > 30.0:
                # The score vanished only because fitted probabilities saturated.
                raise ValueError("offset slope fit diverged: no finite maximum (separable)")
            return a
        hess = float(np.sum(p * (1 - p) * xs * xs))
        step = grad / hess if hess > 1e-12 * scale else grad / scale
        for _ in range(60):
            cand = a + step
            cand_ll = _offset_loglik(cand, xs, off, y)
            if cand_ll >= ll:
                break
            step /= 2.0
        else:
            raise ValueError("offset slope fit: line search failed")
        a, ll = cand, cand_ll
        if not math.isfinite(a):
            raise ValueError("offset slope fit diverged")
    raise ValueError(f"offset slope fit did not converge in {max_iter} iterations")


def offset_slope_ses(
    x: Any, offset: Any, won: Any, a: float, clusters: Sequence[Hashable]
) -> tuple[float, float, int]:
    """(Fisher SE, cluster sandwich SE, clusters) of ``a`` in the offset model."""
    xs = np.asarray(x, dtype=float)
    p = _sigmoid(np.asarray(offset, dtype=float) + a * xs)
    info = float(np.sum(p * (1 - p) * xs * xs))
    if info <= 0:
        raise ValueError("no information about the slope")
    score = (np.asarray(won, dtype=float) - p) * xs
    sums = pd.Series(score).groupby(pd.Series(list(clusters))).sum().to_numpy(dtype=float)
    g = len(sums)
    if g < 2:
        raise ValueError("need at least two clusters")
    meat = float(np.sum(sums**2)) * g / (g - 1)
    return 1.0 / math.sqrt(info), math.sqrt(meat) / info, g


def fg_ml_sample(
    rows: pd.DataFrame, margin: Any, *, sd: float = FG_SIGMA_MARGIN
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rows with both nflverse closing moneylines and no tie: ``p_model``, ``p_close``,
    ``offset = logit(p_close)``, ``x = logit(p_model) - logit(p_close)``, ``won``.
    ``sd``: the Normal margin SD of ``p_model`` (default: the frozen 11.75)."""
    m = np.asarray(margin, dtype=float)
    p_model = np.clip(
        np.array([0.5 * (1 + math.erf(v / (sd * math.sqrt(2)))) for v in m]),
        P_CLIP,
        1 - P_CLIP,
    )
    p_close = np.array(
        [
            np.nan if (q := cs.no_vig(h, a)) is None else q
            for h, a in zip(rows["home_moneyline"], rows["away_moneyline"], strict=True)
        ]
    )
    result = rows["result"].to_numpy(dtype=float)
    tie = result == 0
    priced = ~np.isnan(p_close)
    keep = priced & ~tie & ~np.isnan(m)
    off = _logit(p_close[keep])
    sample = pd.DataFrame(
        {
            "game_id": rows["game_id"].to_numpy()[keep],
            "season": rows["season"].to_numpy(dtype=int)[keep],
            "week": rows["week"].to_numpy(dtype=int)[keep],
            "p_model": p_model[keep],
            "p_close": p_close[keep],
            "offset": off,
            "x": _logit(p_model[keep]) - off,
            "won": (result[keep] > 0).astype(float),
            "home_moneyline": rows["home_moneyline"].to_numpy(dtype=float)[keep],
            "away_moneyline": rows["away_moneyline"].to_numpy(dtype=float)[keep],
        }
    )
    return sample, {
        "n_rows": len(rows),
        "n_ties_excluded": int(tie.sum()),
        "n_without_two_moneylines": int((~priced).sum()),
        "n_sample": int(keep.sum()),
    }


def fg_ml_estimate(
    sample: pd.DataFrame, *, test_seasons: Sequence[int] = TEST_SEASONS
) -> cs.SlopeEstimate:
    """Rule 4's training estimate (full precision; ``.as_dict()`` rounds for output)."""
    if set(sample["season"].astype(int)) & set(test_seasons):
        raise ValueError("the market-relative slope must be estimated on training seasons only")
    x, off, won = sample["x"], sample["offset"], sample["won"]
    a_hat = fit_offset_slope(x, off, won)
    se_f, se_c, g = offset_slope_ses(x, off, won, a_hat, _clusters(sample))
    se = max(se_f, se_c)
    return cs.SlopeEstimate(
        market="fg_moneyline_vs_close",
        n=len(sample),
        n_clusters=g,
        a_hat=a_hat,
        se_fisher=se_f,
        se_cluster=se_c,
        se=se,
        z=a_hat / se,
        ci95=(a_hat - Z_CRIT * se, a_hat + Z_CRIT * se),
        a_shrunk=cs.shrink_slope(a_hat, se, Z_CRIT),
    )


def score_fg_ml(test: pd.DataFrame, slopes: Mapping[str, float]) -> dict[str, Any]:
    """Rule 4's one-time test: market, raw model and each slope's value probability."""
    y = test["won"].to_numpy(dtype=float)
    off = test["offset"].to_numpy(dtype=float)
    x = test["x"].to_numpy(dtype=float)
    market = test["p_close"].to_numpy(dtype=float)
    clusters = _clusters(test)
    ll_market = _ll(market, y)
    out: dict[str, Any] = {
        "n_games": len(test),
        "base_rate_home_win": _r(float(np.mean(y))),
        "market_no_vig": {
            "log_loss": _r(float(np.mean(ll_market)), 5),
            "brier": _r(float(np.mean((market - y) ** 2)), 5),
        },
        "coin_log_loss": _r(math.log(2), 5),
        "model_vs_close_sign": {
            "n_model_above_close_home": int(np.sum(x > 0)),
            "n_model_below_close_home": int(np.sum(x < 0)),
        },
    }
    for name, a in slopes.items():
        value = _sigmoid(off + a * x)
        edge_home = value - market
        side_home = edge_home > 0
        edge = np.abs(edge_home)
        side_won = np.where(side_home, y, 1 - y)
        price = np.where(
            side_home,
            test["home_moneyline"].to_numpy(dtype=float),
            test["away_moneyline"].to_numpy(dtype=float),
        )
        block: dict[str, Any] = {
            "slope": _r(a, 5),
            "log_loss": _r(float(np.mean(_ll(value, y))), 5),
            "brier": _r(float(np.mean((value - y) ** 2)), 5),
            "paired_log_loss_minus_market": mean_se(_ll(value, y) - ll_market, clusters),
        }
        for label, cut in (("fire_ge_2", cs.FIRE_EDGE), ("lean", cs.LEAN_EDGE)):
            sel = edge >= cut
            n_sel = int(sel.sum())
            profit = [
                cs.american_profit(float(p)) if w > 0 else -1.0
                for p, w in zip(price[sel], side_won[sel], strict=True)
            ]
            block[label] = {
                "edge_cut": cut,
                "n_games": n_sel,
                "hit_rate": _r(float(np.mean(side_won[sel]))) if n_sel else None,
                "flat_stake_roi_at_close": _r(float(np.mean(profit))) if n_sel else None,
            }
        out[name] = block
    return out
