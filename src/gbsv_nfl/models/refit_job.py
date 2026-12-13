"""Scheduled refit of the served coefficient groups, in shadow mode (never changes active.json).

Batch kind ``refit`` (``python -m gbsv_nfl.batch_job refit``, the idle ACA train job; started by
``function_app.model_refit_timer`` on Tuesdays). One run:

1. **Inputs** (``load_inputs``): public nflverse files (``providers.nflverse_cache``); the
   point-in-time ``pregame`` replay of production ``predict`` (``models.pit_replay``) for every
   season from ``first_train_season`` through the current season's last fully completed week;
   1Q/1H/FG team-game rows from nflverse pbp (production ``aggregate_segment_pbp``).
2. **Holdout plan** (``plan_holdout``): the last ``holdout_seasons`` seasons are the holdout;
   training = earlier seasons only. Season-ordered, never random.
3. **Refit** (``build_candidate``) with the in-repo fitters, on training rows only:
   ``joint_refit.refit`` (v4, elastic net, stack, v3 total); ``model_fixes_round2.qb_stack_rule``
   (QB stacks: active / drop / OOF refit); ``calibration_shrink`` (FG cover/over/team-total
   slopes) and ``model_fixes_round2.fg_ml_estimate`` (FG moneyline market slope), all positive-
   part shrunk; ``segment_params_refit.fit_params`` (1H/1Q shares; SDs and rho carried);
   ``segment_score_refit.refit`` (1H/1Q ridge, walk-forward selection); the 1H/1Q moneyline
   outcome slope (OOF ridge predictions, shrunk). Owner overrides are carried forward; 1H/1Q
   SEGMENT_CALIBRATION entries (no historical 1H/1Q prices) are carried forward.
4. **Score** candidate vs active on the holdout (``model_lifecycle.METRICS``), apply the
   pre-registered gate, and write ``<version>/coefficients.json`` + ``evaluation.json`` and
   ``candidates/latest.json``. ``active.json`` is changed only when
   ``GBSV_NFL_REFIT_AUTO_PROMOTE=true`` (default off) and the gate passed.

Closing lines and prices define events and benchmarks only; they are never model inputs.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models import calibration_shrink as cs
from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.models import joint_refit, qb_adjust_refit, refit_common, segment_params_refit
from gbsv_nfl.models import model_fixes_round2 as mf
from gbsv_nfl.models import model_lifecycle as life
from gbsv_nfl.models import segment_score_refit as ssr
from gbsv_nfl.models.segment_scores import TeamGameRow

logger = logging.getLogger(__name__)

REFIT_PROTOCOL_ID = "scheduled_refit_v1_2026_11_29"
EVALUATION_SCHEMA = "gbsv-nfl-refit-evaluation-v1"
REPLAY_MODE = "pregame"
CONSISTENCY_TOLERANCE = 0.05  # points; the replay records rounded intermediates
GAME_TYPES = refit_common.GAME_TYPES
WORKERS_ENV = "GBSV_NFL_REFIT_WORKERS"
# nflverse closing two-way prices (games.csv); events and benchmarks only, never inputs.
PRICE_COLUMNS: tuple[str, ...] = ("home_spread_odds", "away_spread_odds", "over_odds", "under_odds")
# Rolling-holdout market evidence for the fire-status rule (tracking.fire_status): for FG spread,
# total and moneyline, the paired per-game log loss of the served value probability minus the
# close's two-way no-vig on holdout games. Pre-registered verdicts (full precision):
MARKET_EVIDENCE_RULE: dict[str, Any] = {
    "id": "fg_market_evidence_v1_2026_11_29",
    "min_games": 200,
    "z_crit": 1.959963984540054,
    "supports": "n >= min_games and mean(ll_value - ll_close) + z_crit * se < 0",
    "contradicts": "n >= min_games and mean(ll_value - ll_close) > z_crit * se",
    "neutral": "otherwise (INSUFFICIENT below min_games or without closing prices)",
    "cells": ["FG/spread", "FG/total", "FG/moneyline"],
}


@dataclass(frozen=True)
class RefitProtocol:
    holdout_seasons: int = int(life.PROMOTION_RULE["holdout"]["holdout_seasons"])
    first_train_season: int = int(life.PROMOTION_RULE["holdout"]["first_train_season"])
    first_feature_season: int = int(life.PROMOTION_RULE["holdout"]["first_feature_season"])
    segment_alphas: tuple[float, ...] = ssr.SegmentScoreConfig.alphas
    segment_halflives: tuple[float, ...] = ssr.SegmentScoreConfig.halflives


@dataclass(frozen=True)
class RefitInputs:
    games: pd.DataFrame
    replay: pd.DataFrame
    segment_rows: list[TeamGameRow]
    cutoff: tuple[int, int]
    digests: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HoldoutPlan:
    train_seasons: tuple[int, ...]
    holdout_seasons: tuple[int, ...]
    cutoff: tuple[int, int]


# --- data window ---------------------------------------------------------------------------


def last_complete_week(games: pd.DataFrame, pbp_game_ids: set[str], season: int) -> int | None:
    """Last week W such that every game of weeks <= W of ``season`` is final in games.csv and
    present in pbp (contiguous from week 1)."""
    rows = games[(games["season"] == season) & games["game_type"].isin(GAME_TYPES)]
    last: int | None = None
    for week in sorted(int(w) for w in rows["week"].unique()):
        wk = rows[rows["week"] == week]
        done = wk["result"].notna().all() and set(wk["game_id"].astype(str)) <= pbp_game_ids
        if not done:
            break
        last = week
    return last


def cut_games(games: pd.DataFrame, cutoff: tuple[int, int]) -> pd.DataFrame:
    """REG/POST games up to and including the cutoff week; later games are dropped."""
    season, week = cutoff
    g = games[games["game_type"].isin(GAME_TYPES)]
    late = (g["season"] > season) | ((g["season"] == season) & (g["week"] > week))
    return g.loc[~late].copy()


def plan_holdout(seasons: Sequence[int], cutoff: tuple[int, int], protocol: RefitProtocol) -> Any:
    usable = sorted({int(s) for s in seasons if protocol.first_train_season <= s <= cutoff[0]})
    if len(usable) < protocol.holdout_seasons + 4:
        raise ValueError(f"need >= {protocol.holdout_seasons + 4} seasons, have {usable}")
    if usable != list(range(usable[0], usable[-1] + 1)):
        raise ValueError(f"replay seasons are not contiguous: {usable}")
    holdout = tuple(usable[-protocol.holdout_seasons :])
    train = tuple(s for s in usable if s < min(holdout))
    return HoldoutPlan(train, holdout, cutoff)


# --- projections and scoring ------------------------------------------------------------------


def _col(frame: pd.DataFrame, name: str) -> np.ndarray[Any, Any]:
    if name not in frame.columns:
        raise ValueError(f"replay has no column {name} (coefficient set needs it)")
    out: np.ndarray[Any, Any] = frame[name].fillna(0.0).to_numpy(dtype=float)
    return out


def project(
    frame: pd.DataFrame, joint: reg.JointGroup, qb: reg.QbAdjustGroup
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Served (margin, total) of a coefficient set from the replay's recorded inputs (the
    production formulas of ``stats_ensemble`` / ``stats_joint`` / ``stats_qb_adjust``)."""
    n = len(frame)
    v4 = np.full(n, joint.v4["intercept"])
    for name, column in joint_refit.V4_INPUTS.items():
        v4 = v4 + joint.v4[name] * _col(frame, column)
    enet = np.full(n, joint.enet_intercept)
    for name, c in joint.enet_coefs.items():
        enet = enet + c * _col(frame, f"f_{name}")
    s = joint.stack
    stacked = s["intercept"] + s["enet"] * enet + s["v4"] * v4
    v3 = np.full(n, joint.total_v3["intercept"])
    for name, c in joint.total_v3.items():
        if name != "intercept":
            v3 = v3 + c * _col(frame, f"f_{name}")
    m, t = qb.margin_stack, qb.total_stack
    margin = (
        m["intercept"] + m["margin"] * stacked + m["qb_diff"] * _col(frame, "qbadj_qb_value_diff")
    )
    total = (
        t["intercept"]
        + t["total"] * v3
        + t["qb_sum"] * _col(frame, "qbadj_qb_value_sum")
        + t["backup_sum"] * _col(frame, "qbadj_backup_sum")
    )
    return margin, total


# Downstream serving stages after ``stats_ensemble.predict`` (board.py
# ``_stats_ensemble_predictions``) and how the replay reproduces them.
STAGE_COLUMNS: dict[str, str] = {
    "qb_injury_residual": "residual_margin_adj",
    "rz_total_residual": "rz_total_adj",
    "public_projection": "served_margin",
}
# Groups whose served output is the FG projection (or depends on it): a serving stage the
# replay cannot reproduce makes a change to any of them unpromotable.
FG_PROJECTION_GROUPS: tuple[str, ...] = (
    "joint",
    "qb_adjust",
    "fg_calibration",
    "segment_params",
    "segment_calibration",
)
SERVED_TOLERANCE = 0.1 + 1e-9  # one public rounding step (PUBLIC_SCORE_PRECISION = 1)


def serving_stages(frame: pd.DataFrame) -> dict[str, str]:
    """Each downstream stage: REPRODUCED (replayed), NOT_REPRODUCIBLE or DISABLED.

    ``total_recal`` is inside ``predict``: the replay's ``pred_total`` already includes it and
    the consistency check compares against it. Roster strength is reproduced for key players
    (injury-report Out/Doubtful contributors, ``pit_replay.ROSTER_REPLAY_VARIANT``) when every
    replay row carries that variant; the live board's ESPN reserve/departure component has no
    point-in-time history and is the documented residual. A replay without it (older replay
    code) leaves roster strength NOT_REPRODUCIBLE while it is enabled."""
    from gbsv_nfl.models import roster_strength
    from gbsv_nfl.models.pit_replay import ROSTER_REPLAY_VARIANT

    out = {
        "total_recal": "REPRODUCED (inside predict; checked against pred_total)",
        **{
            stage: ("REPRODUCED" if column in frame.columns else "NOT_REPRODUCIBLE")
            for stage, column in STAGE_COLUMNS.items()
        },
        "roster_strength": (
            "DISABLED"
            if not roster_strength.enabled()
            else f"REPRODUCED_KEY_PLAYERS ({ROSTER_REPLAY_VARIANT}: injury-report Out/Doubtful "
            "contributors x snap value; ESPN reserve/departures not replayed)"
            if "roster_strength_replayed" in frame.columns
            and len(frame) > 0
            and bool((frame["roster_strength_replayed"] == ROSTER_REPLAY_VARIANT).all())
            else "NOT_REPRODUCIBLE (live ESPN roster status, no history)"
        ),
    }
    return out


def stage_blocks(stages: Mapping[str, str], changed: Sequence[str]) -> list[str]:
    """Refusals: a changed FG-projection group whose served output depends on a stage the
    replay cannot reproduce (never a silent pass)."""
    missing = [k for k, v in stages.items() if v.startswith("NOT_REPRODUCIBLE")]
    affected = [g for g in changed if g in FG_PROJECTION_GROUPS]
    if not missing or not affected:
        return []
    return [
        f"served FG projection depends on serving stages the replay cannot reproduce "
        f"({', '.join(missing)}); changed groups {affected} are not promotable"
    ]


def served_projection(
    frame: pd.DataFrame, joint: reg.JointGroup, qb: reg.QbAdjustGroup
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """What the board serves for a coefficient set: ``project`` plus the replayed
    QB/injury residual and red-zone total adjustments (both independent of the registry
    coefficients), then the public score projection (rounding to one decimal)."""
    from gbsv_nfl.pipeline.board_projection import public_projection

    m, t = pre_public_projection(frame, joint, qb)
    out_m, out_t = np.empty(len(m)), np.empty(len(m))
    for i, (mi, ti) in enumerate(zip(m, t, strict=True)):
        pub = public_projection({"home_margin": float(mi), "total": float(ti)})
        assert pub is not None
        out_m[i], out_t[i] = pub["home_margin"], pub["total"]
    return out_m, out_t


def pre_public_projection(
    frame: pd.DataFrame, joint: reg.JointGroup, qb: reg.QbAdjustGroup
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The served margin/total before the public rounding (``served_projection``'s input)."""
    margin, total = project(frame, joint, qb)
    adj_m = _col(frame, "residual_margin_adj") if "residual_margin_adj" in frame else 0.0
    adj_t = _col(frame, "rz_total_adj") if "rz_total_adj" in frame else 0.0
    return np.round(margin + adj_m, 2), np.round(total + adj_t, 2)


# A served mismatch beyond one rounding step counts as reproduced only when nudging the
# unrounded projection by at most CONSISTENCY_TOLERANCE reproduces the replay's published
# pair exactly: public_projection rounds margin and total, then home, away and the margin
# again, so a 0.01-point difference at a boundary can move the published margin by 0.2.
ROUNDING_SEARCH_STEPS = 21


def rounding_explained(m0: float, t0: float, served_m: float, served_t: float) -> bool:
    """True when some (dm, dt) within +-CONSISTENCY_TOLERANCE maps (m0+dm, t0+dt) through
    ``public_projection`` onto exactly the replay's published (served_m, served_t)."""
    from gbsv_nfl.pipeline.board_projection import public_projection

    grid = np.linspace(-CONSISTENCY_TOLERANCE, CONSISTENCY_TOLERANCE, ROUNDING_SEARCH_STEPS)
    for dm in grid:
        for dt in grid:
            pub = public_projection({"home_margin": m0 + float(dm), "total": t0 + float(dt)})
            if (
                pub is not None
                and abs(pub["home_margin"] - served_m) <= 1e-9
                and abs(pub["total"] - served_t) <= 1e-9
            ):
                return True
    return False


def _clusters(seasons: Any, weeks: Any) -> list[tuple[int, int]]:
    return list(
        zip(
            np.asarray(seasons, dtype=int).tolist(),
            np.asarray(weeks, dtype=int).tolist(),
            strict=True,
        )
    )


def paired_metric(name: str, cand: Any, active: Any, seasons: Any, weeks: Any) -> dict[str, Any]:
    """Paired loss comparison + the gate's decision for one metric (full precision)."""
    c, a = np.asarray(cand, dtype=float), np.asarray(active, dtype=float)
    spec = life.METRICS[name]
    out: dict[str, Any] = {"n": len(c), "groups": spec["groups"], "loss": spec["loss"]}
    if len(c) < 2:
        out.update(diff=None, decision=life.INSUFFICIENT)
        return out
    stats = mf.mean_se_raw(c - a, _clusters(seasons, weeks))
    out.update(
        candidate_mean_loss=float(np.mean(c)),
        active_mean_loss=float(np.mean(a)),
        diff=stats,
        decision=life.metric_decision(stats, int(spec["min_rows"])),
    )
    return out


def _ll(p: Any, y: Any) -> np.ndarray[Any, Any]:
    return mf._ll(p, y)


def _platt_loss(edge: Any, won: Any, a: float, sd: float) -> np.ndarray[Any, Any]:
    p = 1.0 / (1.0 + np.exp(-a * np.asarray(edge, dtype=float) / sd))
    return _ll(p, won)


def _side_rows(frame: pd.DataFrame, line: str, actual: str) -> np.ndarray[Any, Any]:
    diff = (frame[actual] - frame[line]).to_numpy(dtype=float)
    keep: np.ndarray[Any, Any] = (diff != 0) & ~np.isnan(diff)
    return keep


def _segment_fit(block: Mapping[str, Any]) -> ssr.SegmentFit:
    return ssr.SegmentFit(
        float(block["alpha"]),
        float(block["intercept"]),
        np.asarray(block["coef"], dtype=float),
        np.asarray(block["mean"], dtype=float),
        np.asarray(block["scale"], dtype=float),
    )


def _ridge_preds(
    rows: Sequence[TeamGameRow], outcomes: pd.DataFrame, group: reg.SegmentScoresGroup
) -> tuple[ssr.Design, dict[str, np.ndarray[Any, Any]]]:
    # Production parity (segment_scores.team_features / predict_team_points): a variable a
    # team has not observed falls back to this set's raw_means; SegmentFit.predict floors at 0.
    features = ssr.pregame_features(rows, float(group.halflife_games), fallback=group.raw_means)
    design = ssr.build_design(outcomes, features)
    preds = {
        seg: _segment_fit(group.segments[seg].model_dump()).predict(design.x)
        for seg in ssr.SEGMENTS
    }
    return design, preds


def _by_row(design: ssr.Design, values: np.ndarray[Any, Any]) -> dict[tuple[str, int], float]:
    home = design.x[:, -1] == 1.0
    return {
        (str(g), int(h)): float(v) for g, h, v in zip(design.game_id, home, values, strict=True)
    }


# --- candidate -----------------------------------------------------------------------------


def _frame(inputs: RefitInputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = cut_games(inputs.games, inputs.cutoff)
    replay = inputs.replay
    season, week = inputs.cutoff
    late = (replay["season"] > season) | ((replay["season"] == season) & (replay["week"] > week))
    replay = replay.loc[~late]
    seasons = sorted(int(s) for s in replay["season"].unique())
    joint_refit.validate_coverage(replay, games, seasons)
    frame = joint_refit.attach_outcomes(replay, games)
    prices = [c for c in PRICE_COLUMNS if c in games.columns]
    ml = games.loc[:, ["game_id", "home_moneyline", "away_moneyline", *prices]]
    frame = frame.merge(ml, on="game_id", how="left", validate="one_to_one")
    return frame, games


def build_candidate(
    inputs: RefitInputs,
    active: reg.CoefficientSet,
    active_sha: str,
    *,
    now: datetime,
    protocol: RefitProtocol | None = None,
    version: str | None = None,
) -> tuple[reg.CoefficientSet, dict[str, Any]]:
    """Refit every refittable group on training seasons; score vs ``active`` on the holdout."""
    protocol = protocol or RefitProtocol()
    now = now.astimezone(UTC)
    frame, games = _frame(inputs)
    plan = plan_holdout(frame["season"].unique(), inputs.cutoff, protocol)
    train_frame = frame[frame["season"].isin(plan.train_seasons)].reset_index(drop=True)
    hold = frame[frame["season"].isin(plan.holdout_seasons)].reset_index(drop=True)
    if set(train_frame["season"]) & set(plan.holdout_seasons):
        raise AssertionError("training rows include holdout seasons")
    holdout = tuple(plan.holdout_seasons)
    act = active.groups
    cand: dict[str, Any] = act.model_dump(mode="json")
    notes: dict[str, Any] = {}

    # --- joint (training seasons only; the fitter never sees a holdout row) --------------
    train = plan.train_seasons
    cfg = joint_refit.RefitConfig(train_seasons=train, fold_seasons=train[2:], test_seasons=holdout)
    joint = joint_refit.refit(train_frame, cfg, score_test=False)
    jc = joint_refit.coefficients(joint)
    enet = dict(jc["enet"])
    refit_joint = {
        **cand["joint"],
        "v4": jc["v4"],
        "enet_intercept": enet.pop("intercept"),
        "enet_coefs": enet,
        "stack": jc["stack"],
        "total_v3": jc["total_v3"],
    }
    blocked: list[str] = []
    violations = reg.absence_sign_violations(reg.JointGroup.model_validate(refit_joint))
    if violations:
        # The served injury residual (fixed stats_residual.COEFS) would make a team's own
        # absences raise its margin under these coefficients: keep the active joint set.
        notes["joint_refit_rejected"] = {"reason": "absence-sign invariant", "groups": violations}
        blocked.append(
            "joint refit breaks the absence-sign invariant of the served injury residual "
            f"({sorted(violations)}); joint and qb_adjust carried forward"
        )
    else:
        cand["joint"] = refit_joint

    # --- QB stacks: active / drop / out-of-fold refit on training OOF rows ---------------
    qb_rule = {
        kind: mf.qb_stack_rule(
            joint.oof,
            kind,
            test_seasons=holdout,
            committed=getattr(act.qb_adjust, f"{kind}_stack"),
        )
        for kind in ("margin", "total")
    }
    margin_stack, total_stack = qb_rule["margin"]["served_stack"], qb_rule["total"]["served_stack"]
    if blocked:  # the joint refit was rejected: the whole active QB group stays
        margin_stack, total_stack = (
            dict(act.qb_adjust.margin_stack),
            dict(act.qb_adjust.total_stack),
        )
    else:
        cand["qb_adjust"].update(
            margin_stack=margin_stack,
            total_stack=total_stack,
            stack_rule=REFIT_PROTOCOL_ID,
            stack_status=f"QB_STACK_{qb_rule['margin']['chosen'].upper()}_"
            f"{qb_rule['total']['chosen'].upper()}",
        )
    notes["qb_stack_rule"] = {k: {**v, "kind": k} for k, v in qb_rule.items()}

    # --- calibration slopes: ADR_CALIBRATION_SHRINK rule on training OOF rows ------------
    cover_sd = act.fg_calibration.cal_cover.sd
    over_sd = act.fg_calibration.cal_over.sd
    rows = joint.oof[joint.oof["cal_stacked"].notna()]
    oof_margin = np.asarray(
        qb_adjust_refit.apply(margin_stack, rows, mf.margin_inputs("cal_stacked")), dtype=float
    )
    oof_total_rows = np.asarray(
        qb_adjust_refit.apply(total_stack, rows, mf.total_inputs("oof_total")), dtype=float
    )
    oof_total_all = np.asarray(
        qb_adjust_refit.apply(total_stack, joint.oof, mf.total_inputs("oof_total")), dtype=float
    )
    est_cover = cs.estimate(
        cs._side_sample(rows, oof_margin, "spread_line", "result", cover_sd), "fg_cover"
    )
    est_over = cs.estimate(
        cs._side_sample(joint.oof, oof_total_all, "total_line", "total", over_sd), "fg_over"
    )
    fg_ml_train, fg_ml_counts = mf.fg_ml_sample(
        rows, oof_margin, sd=act.fg_calibration.cal_moneyline_market.sd
    )
    est_ml = mf.fg_ml_estimate(fg_ml_train, test_seasons=holdout)
    sig_team = segment_params_refit.sigmas(act.segment_params.params["fg"])["team"]
    est_tt = cs.estimate(
        cs.team_total_sample(rows, oof_margin, oof_total_rows, sig_team), "fg_team_total"
    )
    fc = cand["fg_calibration"]
    fc["cal_cover"]["a"] = round(est_cover.a_shrunk, 5)
    fc["cal_over"]["a"] = round(est_over.a_shrunk, 5)
    fc["cal_method"] = "platt_oof_shrunk_v1_scheduled_refit"
    fc["cal_moneyline_market"]["a"] = round(est_ml.a_shrunk, 5)
    fc["cal_moneyline_method"] = "fg_ml_market_relative_oof_shrunk_v1_scheduled_refit"
    beta = act.segment_calibration.mc_to_analytic_beta
    mean_beta = (beta["fg/home_team_total"] + beta["fg/away_team_total"]) / 2.0
    sc = cand["segment_calibration"]
    tt_b = sc["entries"]["fg/team_total"][1]
    sc["entries"]["fg/team_total"] = [round(est_tt.a_shrunk / mean_beta, 4), tt_b]
    if est_tt.a_shrunk == 0.0:
        sc["shrunk_entries"] = sorted({*sc["shrunk_entries"], "fg/team_total"})
        sc["fire_thresholds"]["fg/team_total"] = None
    notes["calibration_rule_outputs"] = {
        "rule": cs.RULE_ID,
        "fg_cover": est_cover.as_dict(),
        "fg_over": est_over.as_dict(),
        "fg_moneyline_market": est_ml.as_dict() | {"counts": fg_ml_counts},
        "fg_team_total_analytic": est_tt.as_dict(),
        "fire_thresholds_note": "positive slopes keep the active fire thresholds (recomputing "
        "them needs historical prices the repo does not have)",
    }

    # --- segment outcomes (labels) from pbp ----------------------------------------------
    season_c = inputs.cutoff[0]
    pbp_seasons = list(range(protocol.first_feature_season, season_c + 1))
    seg_rows = [r for r in inputs.segment_rows if int(str(r[1])[:4]) <= season_c]
    outcomes = refit_common.segment_outcomes(
        seg_rows, games, pbp_seasons, allow_extra_pbp=(season_c,)
    )
    weeks = games.set_index("game_id")["week"]

    # --- segment shares (training seasons, candidate projection) -------------------------
    cand_joint = reg.JointGroup.model_validate(cand["joint"])
    cand_qb = reg.QbAdjustGroup.model_validate(cand["qb_adjust"])
    served_train = train_frame.copy()
    served_train["pred_margin"], served_train["pred_total"] = served_projection(
        served_train, cand_joint, cand_qb
    )
    share_train = segment_params_refit.build_frame(
        served_train, outcomes[outcomes["season"].isin(train)]
    )
    fitted = segment_params_refit.fit_params(share_train)
    for seg in mf.SHARE_SEGMENTS:
        kh, ka = round(fitted[seg][0], 4), round(fitted[seg][1], 4)
        cand["segment_params"]["params"][seg] = [kh, ka, *cand["segment_params"]["params"][seg][2:]]
    notes["segment_shares"] = {
        "n_train_games": len(share_train),
        "fitted_full": {k: list(v) for k, v in fitted.items()},
        "served": "1H/1Q shares only; SDs and rho carried from the active set",
    }

    # --- segment scores ridge (walk-forward selection on training seasons) ----------------
    t_last = max(train)
    score_train = tuple(range(protocol.first_feature_season, t_last + 1))
    sconfig = ssr.SegmentScoreConfig(
        feature_first_season=protocol.first_feature_season,
        fold_seasons=tuple(range(protocol.first_feature_season + 2, t_last + 1)),
        holdout_train_seasons=score_train,
        test_seasons=holdout,
        production_train_seasons=score_train,
        alphas=protocol.segment_alphas,
        halflives=protocol.segment_halflives,
    )
    sres = ssr.refit(seg_rows, outcomes, sconfig)
    cand["segment_scores"] = ssr.coefficients(
        sres.holdout_fits, sres.halflife, sres.holdout_raw_means, score_train
    )
    notes["segment_scores_selection"] = {
        "halflife_games": sres.halflife,
        "alpha": sres.alphas,
        "train_seasons": [min(score_train), max(score_train)],
    }

    # --- 1H/1Q moneyline outcome slope (OOF ridge predictions, shrunk) -------------------
    cand_scores = reg.SegmentScoresGroup.model_validate(cand["segment_scores"])
    hl = float(cand_scores.halflife_games)
    design = ssr.build_design(
        outcomes, ssr.pregame_features(seg_rows, hl, fallback=cand_scores.raw_means)
    )
    gids, season_of = design.game_id[0::2], design.season[0::2]
    week_of = np.array([int(weeks[g]) for g in gids])
    ml_folds = tuple(range(protocol.first_feature_season + 2, t_last + 1))
    for seg in mf.SHARE_SEGMENTS:
        key = mf.SEGMENT_RIDGE_KEY[seg]
        alpha = float(cand_scores.segments[key].alpha)
        y = design.y[key]
        pred = np.full(len(y), np.nan)
        for season in ml_folds:
            fit_rows = (design.season >= protocol.first_feature_season) & (design.season < season)
            score = design.season == season
            fit = ssr.fit_segment(design.x[fit_rows], y[fit_rows], alpha)
            pred[score] = fit.predict(design.x[score])
        mask = np.isin(season_of, ml_folds)
        sample = mf.ml_sample(
            gids[mask],
            season_of[mask],
            week_of[mask],
            pred[0::2][mask],
            pred[1::2][mask],
            y[0::2][mask],
            y[1::2][mask],
            seg,
            tuple(cand["segment_params"]["params"][seg]),
        )
        est = mf.ml_outcome_estimate(sample, seg, test_seasons=holdout)
        cand["segment_outcome_calibration"]["entries"][f"{seg}/moneyline"] = round(est.a_shrunk, 4)
        notes.setdefault("segment_ml_outcome_rule_outputs", {})[seg] = est.as_dict()
    cand["segment_outcome_calibration"]["method"] = (
        "segment_ml_outcome_platt_oof_shrunk_scheduled_refit"
    )

    # --- owner overrides: carried forward unchanged --------------------------------------
    overrides = []
    for o in active.owner_overrides:
        rule_now = reg.get_path(cand, o.path)
        reg.set_path(cand, o.path, o.value)
        overrides.append(
            reg.OwnerOverride(
                path=o.path, value=o.value, rule_output=rule_now, adr=o.adr, set_on=o.set_on
            )
        )

    groups = reg.CoefficientGroups.model_validate(cand)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    version = version or f"refit-{inputs.cutoff[0]}w{inputs.cutoff[1]:02d}-{stamp}"
    trained = {
        "joint": [min(train), max(train)],
        "fg_calibration": [min(train[2:]), max(train)],
        "qb_adjust": [min(train[2:]), max(train)],
        "segment_scores": [min(score_train), max(score_train)],
        "segment_params": [min(train), max(train)],
        "segment_calibration": None,
        "segment_outcome_calibration": [min(ml_folds), max(ml_folds)],
    }
    provenance = {
        g: reg.GroupProvenance(
            method=f"{REFIT_PROTOCOL_ID} ({g})",
            trained_seasons=trained[g],
            evidence=reg.evaluation_blob(version),
            status="REFIT_CANDIDATE",
        )
        for g in reg.GROUP_NAMES
    }
    provenance["segment_calibration"] = reg.GroupProvenance(
        method="carried forward: 1H/1Q not refittable (no historical 1H/1Q prices); FG team "
        "total re-estimated by the shrink rule (owner override retained where set)",
        trained_seasons=active.provenance["segment_calibration"].trained_seasons,
        evidence=reg.evaluation_blob(version),
        status="CARRIED_FORWARD",
    )
    candidate = reg.CoefficientSet(
        schema_version=reg.SCHEMA_VERSION,
        version=version,
        created_at_utc=now,
        kind="refit_candidate",
        parent_version=active.version,
        groups=groups,
        provenance=provenance,
        owner_overrides=overrides,
        notes=f"{REFIT_PROTOCOL_ID}: trained {min(train)}-{max(train)}, holdout "
        f"{min(holdout)}-{max(holdout)} through week {inputs.cutoff[1]}",
    )

    # --- holdout scoring -------------------------------------------------------------------
    metrics, consistency = score_holdout(
        hold, outcomes, seg_rows, weeks, candidate.groups, act, holdout
    )
    changed = life.changed_groups(candidate, active)
    stages = serving_stages(hold)
    blocked.extend(stage_blocks(stages, changed))
    gate = life.gate(
        metrics, changed_groups=changed, consistency_ok=consistency["ok"], blocked=blocked
    )
    in_sample = {}
    for g, prov in active.provenance.items():
        if prov.trained_seasons is not None:
            lo, hi = prov.trained_seasons
            overlap = [s for s in holdout if lo <= s <= hi]
            if overlap:
                in_sample[g] = overlap
    candidate_bytes = reg.canonical_bytes(candidate)
    # The shadow experiment cannot modify the registered promotion gate.
    from gbsv_nfl.models.player_production_research import evaluate_player_production
    from gbsv_nfl.models.recent_form_research import evaluate_recent_form

    try:
        form_research = evaluate_recent_form(frame)
    except Exception as error:
        logger.warning("Recent-form shadow evaluation unavailable: %s", type(error).__name__)
        form_research = {"status": "ERROR", "reason": type(error).__name__}
    try:
        player_research = evaluate_player_production(frame)
    except Exception as error:
        logger.warning("Player-production shadow evaluation unavailable: %s", type(error).__name__)
        player_research = {"status": "ERROR", "reason": type(error).__name__}
    evaluation = {
        "schema_version": EVALUATION_SCHEMA,
        "protocol": REFIT_PROTOCOL_ID,
        "rule": life.PROMOTION_RULE,
        "created_at_utc": now.isoformat(),
        "candidate_version": version,
        "candidate_sha256": reg.sha256_hex(candidate_bytes),
        "candidate_groups_sha256": reg.groups_sha256(candidate),
        "active_version": active.version,
        "active_sha256": active_sha,
        "data_window": {
            "cutoff": {"season": inputs.cutoff[0], "week": inputs.cutoff[1]},
            "train_seasons": list(train),
            "holdout_seasons": list(holdout),
            "replay_mode": REPLAY_MODE,
            "n_train_games": len(train_frame),
            "n_holdout_games": len(hold),
        },
        "leakage_checks": {
            "joint_fit_seasons": sorted(int(s) for s in train_frame["season"].unique()),
            "segment_score_fit_seasons": list(score_train),
            "holdout_seasons_in_any_fit": sorted(
                set(holdout)
                & ({*train_frame["season"].astype(int)} | set(score_train) | set(ml_folds))
            ),
            "split": "season-ordered; no random split",
        },
        "active_trained_on_holdout_seasons": in_sample,
        "active_in_sample_note": "groups listed were fit on some holdout seasons; that biases the "
        "comparison toward the active set (conservative for promotion)",
        "market_evidence": consistency.pop("market_evidence"),
        "consistency_check": consistency,
        "serving_stages": stages,
        "metrics": metrics,
        "gate": gate,
        "changed_groups": changed,
        "owner_overrides": [o.model_dump(mode="json") for o in overrides],
        "refit_notes": _jsonable(notes),
        "recent_form_research": _jsonable(form_research),
        "player_production_research": _jsonable(player_research),
        "inputs": inputs.digests,
    }
    if evaluation["leakage_checks"]["holdout_seasons_in_any_fit"]:
        raise AssertionError("a fitter trained on a holdout season")
    return candidate, evaluation


def _jsonable(value: Any) -> Any:
    def default(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    return json.loads(json.dumps(value, default=default, allow_nan=True))


def _verdict(stats: Mapping[str, Any] | None, n: int) -> str:
    rule = MARKET_EVIDENCE_RULE
    if stats is None or n < int(rule["min_games"]):
        return "INSUFFICIENT"
    mean, se, z = float(stats["mean"]), float(stats["se"]), float(rule["z_crit"])
    if mean + z * se < 0:
        return "SUPPORTS"
    if mean > z * se:
        return "CONTRADICTS"
    return "NEUTRAL"


def _side_market_evidence(
    hold: pd.DataFrame,
    proj: np.ndarray[Any, Any],
    *,
    line: str,
    actual: str,
    price_a: str,
    price_b: str,
    cal: reg.PlattCalibration,
) -> dict[str, Any]:
    from gbsv_nfl.pipeline.board_pricing import fire, market_anchored_prob

    if price_a not in hold.columns or price_b not in hold.columns:
        return {"verdict": "INSUFFICIENT", "n": 0, "reason": "no closing prices in games.csv"}
    edge = np.asarray(proj, dtype=float) - hold[line].to_numpy(dtype=float)
    diff = (hold[actual] - hold[line]).to_numpy(dtype=float)
    nv = np.array(
        [
            np.nan if (m := cs.no_vig(a, b)) is None else m
            for a, b in zip(hold[price_a], hold[price_b], strict=True)
        ]
    )
    keep = (diff != 0) & ~np.isnan(diff) & ~np.isnan(nv)
    if keep.sum() < 2:
        return {"verdict": "INSUFFICIENT", "n": int(keep.sum())}
    edge, won, nv = edge[keep], (diff[keep] > 0).astype(float), nv[keep]
    stats_p = 1.0 / (1.0 + np.exp(-cal.a * edge / cal.sd))
    value = np.array(
        [market_anchored_prob(float(p), float(m)) for p, m in zip(stats_p, nv, strict=True)]
    )
    s, w = hold["season"].to_numpy(dtype=int)[keep], hold["week"].to_numpy(dtype=int)[keep]
    paired = mf.mean_se_raw(_ll(value, won) - _ll(nv, won), _clusters(s, w))
    side_a = value >= nv
    side_edge = np.abs(value - nv)
    rated = np.array([fire(float(e)) for e in side_edge]) >= 2
    side_won = np.where(side_a, won, 1.0 - won)
    price = np.where(side_a, hold[price_a].to_numpy()[keep], hold[price_b].to_numpy()[keep])
    profit = [
        cs.american_profit(float(p)) if wn > 0 else -1.0
        for p, wn in zip(price[rated], side_won[rated], strict=True)
    ]
    return {
        "verdict": _verdict(paired, int(keep.sum())),
        "n": int(keep.sum()),
        "paired_log_loss_value_minus_close": paired,
        "fire_ge_2": {
            "n": int(rated.sum()),
            "hit_rate": float(np.mean(side_won[rated])) if rated.any() else None,
            "flat_roi_at_closing_price": float(np.mean(profit)) if profit else None,
        },
    }


def market_evidence(
    hold: pd.DataFrame, margin: Any, total: Any, cal: reg.FgCalibrationGroup
) -> dict[str, Any]:
    """FG spread/total/moneyline value-vs-close evidence of one coefficient set on the holdout."""
    out = {
        "FG/spread": _side_market_evidence(
            hold,
            margin,
            line="spread_line",
            actual="result",
            price_a="home_spread_odds",
            price_b="away_spread_odds",
            cal=cal.cal_cover,
        ),
        "FG/total": _side_market_evidence(
            hold,
            total,
            line="total_line",
            actual="total",
            price_a="over_odds",
            price_b="under_odds",
            cal=cal.cal_over,
        ),
    }
    sample, _ = mf.fg_ml_sample(hold, margin, sd=cal.cal_moneyline_market.sd)
    if len(sample) < 2:
        out["FG/moneyline"] = {"verdict": "INSUFFICIENT", "n": len(sample)}
        return out
    a = cal.cal_moneyline_market.a
    value = mf._sigmoid(sample["offset"] + a * sample["x"])
    won = sample["won"].to_numpy(dtype=float)
    paired = mf.mean_se_raw(
        _ll(value, won) - _ll(sample["p_close"], won), _clusters(sample["season"], sample["week"])
    )
    out["FG/moneyline"] = {
        "verdict": _verdict(paired, len(sample)),
        "n": len(sample),
        "paired_log_loss_value_minus_close": paired,
    }
    return out


def score_holdout(
    hold: pd.DataFrame,
    outcomes: pd.DataFrame,
    seg_rows: Sequence[TeamGameRow],
    weeks: pd.Series[Any],
    cand: reg.CoefficientGroups,
    act: reg.CoefficientGroups,
    holdout: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every gate metric on holdout rows, candidate vs active, plus the consistency check."""
    metrics: dict[str, Any] = {}
    s, w = hold["season"].to_numpy(dtype=int), hold["week"].to_numpy(dtype=int)
    base_m, base_t = project(hold, act.joint, act.qb_adjust)
    cm, ct = served_projection(hold, cand.joint, cand.qb_adjust)
    am, at = served_projection(hold, act.joint, act.qb_adjust)
    consistency: dict[str, Any] = {
        "tolerance_points": CONSISTENCY_TOLERANCE,
        "served_tolerance_points": SERVED_TOLERANCE,
        "checks": "predict output (pred_margin/pred_total: QB stack and total recalibration) "
        "and the board's served projection (served_margin/served_total: residuals and public "
        "rounding) of the active set, recomputed from replay inputs",
    }
    needed = {"pred_margin", "pred_total", "served_margin", "served_total"}
    if needed <= set(hold.columns):
        dm = float(np.max(np.abs(base_m - hold["pred_margin"].to_numpy(dtype=float))))
        dt = float(np.max(np.abs(base_t - hold["pred_total"].to_numpy(dtype=float))))
        sm = float(np.max(np.abs(am - hold["served_margin"].to_numpy(dtype=float))))
        st = float(np.max(np.abs(at - hold["served_total"].to_numpy(dtype=float))))
        served_m = hold["served_margin"].to_numpy(dtype=float)
        served_t = hold["served_total"].to_numpy(dtype=float)
        pm, pt = pre_public_projection(hold, act.joint, act.qb_adjust)
        # A missing or non-finite value is never reproduced (NaN compares false, so it must be
        # caught explicitly rather than fall through the tolerance comparisons).
        non_finite = ~(
            np.isfinite(served_m)
            & np.isfinite(served_t)
            & np.isfinite(am)
            & np.isfinite(at)
            & np.isfinite(pm)
            & np.isfinite(pt)
        )
        beyond = np.flatnonzero(
            non_finite
            | (np.abs(am - served_m) > SERVED_TOLERANCE)
            | (np.abs(at - served_t) > SERVED_TOLERANCE)
        )
        unexplained = [
            int(i)
            for i in beyond
            if non_finite[i]
            or not rounding_explained(
                float(pm[i]), float(pt[i]), float(served_m[i]), float(served_t[i])
            )
        ]
        consistency.update(
            max_abs_margin_diff=dm,
            max_abs_total_diff=dt,
            max_abs_served_margin_diff=sm,
            max_abs_served_total_diff=st,
            served_rows_beyond_one_step=len(beyond),
            served_rows_rounding_explained=len(beyond) - len(unexplained),
            served_rows_unexplained=len(unexplained),
            served_rows_non_finite=int(non_finite.sum()),
            served_rule="a published margin/total more than one rounding step from the replay "
            "counts as reproduced only when a nudge of at most tolerance_points to the unrounded "
            "projection reproduces the replay's published pair exactly",
        )
        consistency["ok"] = bool(
            dm <= CONSISTENCY_TOLERANCE and dt <= CONSISTENCY_TOLERANCE and not unexplained
        )
    else:
        consistency["ok"] = False
        consistency["reason"] = f"replay lacks {sorted(needed - set(hold.columns))}"
    result = hold["result"].to_numpy(dtype=float)
    total = hold["total"].to_numpy(dtype=float)
    metrics["fg_margin_abs_error"] = paired_metric(
        "fg_margin_abs_error", np.abs(cm - result), np.abs(am - result), s, w
    )
    metrics["fg_total_abs_error"] = paired_metric(
        "fg_total_abs_error", np.abs(ct - total), np.abs(at - total), s, w
    )
    for name, line, actual, cp, ap, cal_c, cal_a in (
        (
            "fg_cover_log_loss",
            "spread_line",
            "result",
            cm,
            am,
            cand.fg_calibration.cal_cover,
            act.fg_calibration.cal_cover,
        ),
        (
            "fg_over_log_loss",
            "total_line",
            "total",
            ct,
            at,
            cand.fg_calibration.cal_over,
            act.fg_calibration.cal_over,
        ),
    ):
        keep = _side_rows(hold, line, actual)
        won = (hold[actual] - hold[line]).to_numpy(dtype=float)[keep] > 0
        ln = hold[line].to_numpy(dtype=float)[keep]
        metrics[name] = paired_metric(
            name,
            _platt_loss(cp[keep] - ln, won, cal_c.a, cal_c.sd),
            _platt_loss(ap[keep] - ln, won, cal_a.a, cal_a.sd),
            s[keep],
            w[keep],
        )
    c_ml, _ = mf.fg_ml_sample(hold, cm, sd=cand.fg_calibration.cal_moneyline_market.sd)
    a_ml, _ = mf.fg_ml_sample(hold, am, sd=act.fg_calibration.cal_moneyline_market.sd)
    c_ml, a_ml = c_ml.set_index("game_id"), a_ml.set_index("game_id")
    ids = [g for g in c_ml.index if g in a_ml.index]
    c_ml, a_ml = c_ml.loc[ids], a_ml.loc[ids]

    def ml_loss(sample: pd.DataFrame, a: float) -> np.ndarray[Any, Any]:
        z = sample["offset"].to_numpy(dtype=float) + a * sample["x"].to_numpy(dtype=float)
        return _ll(mf._sigmoid(z), sample["won"].to_numpy(dtype=float))

    metrics["fg_moneyline_log_loss"] = paired_metric(
        "fg_moneyline_log_loss",
        ml_loss(c_ml, cand.fg_calibration.cal_moneyline_market.a),
        ml_loss(a_ml, act.fg_calibration.cal_moneyline_market.a),
        c_ml["season"],
        c_ml["week"],
    )

    # 1H/1Q share x FG projection (segment_params)
    hold_out = outcomes[outcomes["season"].isin(list(holdout))]
    frames = {}
    for label, (mg, tt) in (("cand", (cm, ct)), ("act", (am, at))):
        f = hold.loc[:, ["game_id", "season"]].copy()
        f["pred_margin"], f["pred_total"] = mg, tt
        built = segment_params_refit.build_frame(f, hold_out)
        built["week"] = built["game_id"].map(weeks).astype(int)
        frames[label] = built
    for seg in mf.SHARE_SEGMENTS:
        co = mf._segment_outcomes(frames["cand"], seg, tuple(cand.segment_params.params[seg]))
        ao = mf._segment_outcomes(frames["act"], seg, tuple(act.segment_params.params[seg]))
        for part in ("home", "away", "margin", "total"):
            y, mc, sc_ = co[part]
            _, ma, sa = ao[part]
            name = f"seg_{seg}_{part}_nll"
            metrics[name] = paired_metric(
                name,
                segment_params_refit._game_nll(y, mc, sc_),
                segment_params_refit._game_nll(y, ma, sa),
                frames["cand"]["season"],
                frames["cand"]["week"],
            )

    # 1H/1Q ridge points and moneyline outcome slope
    cd, cpred = _ridge_preds(seg_rows, hold_out, cand.segment_scores)
    ad, apred = _ridge_preds(seg_rows, hold_out, act.segment_scores)
    seg_of = {"1h": "h1", "1q": "q1"}
    for seg, key in seg_of.items():
        cy, ay = _by_row(cd, cd.y[key]), _by_row(ad, ad.y[key])
        cv, av = _by_row(cd, cpred[key]), _by_row(ad, apred[key])
        both = sorted(k for k in cv if k in av)
        actual_pts = np.array([cy[k] for k in both])
        if any(cy[k] != ay[k] for k in both):
            raise AssertionError("segment designs disagree on outcomes")
        rs = np.array([int(str(k[0])[:4]) for k in both])
        rw = np.array([int(weeks[k[0]]) for k in both])
        name = f"seg_{seg}_points_abs_error"
        metrics[name] = paired_metric(
            name,
            np.abs(np.array([cv[k] for k in both]) - actual_pts),
            np.abs(np.array([av[k] for k in both]) - actual_pts),
            rs,
            rw,
        )
        games_both = sorted({k[0] for k in both if (k[0], 0) in cv and (k[0], 1) in cv})

        def sample(
            values: Mapping[tuple[str, int], float],
            ys: Mapping[Any, float],
            params: Sequence[float],
            games_both: list[str] = games_both,
            seg: str = seg,
        ) -> Any:
            return mf.ml_sample(
                np.array(games_both, dtype=object),
                [int(str(g)[:4]) for g in games_both],
                [int(weeks[g]) for g in games_both],
                [values[(g, 1)] for g in games_both],
                [values[(g, 0)] for g in games_both],
                [ys[(g, 1)] for g in games_both],
                [ys[(g, 0)] for g in games_both],
                seg,
                params,
            )

        # Each set's own SEGMENT_PARAMS margin SD prices its analytic probability.
        cs_ = sample(cv, cy, cand.segment_params.params[seg])
        as_ = sample(av, ay, act.segment_params.params[seg])
        a_c = cand.segment_outcome_calibration.entries.get(f"{seg}/moneyline")
        a_a = act.segment_outcome_calibration.entries.get(f"{seg}/moneyline")
        name = f"seg_{seg}_moneyline_log_loss"
        if a_c is None or a_a is None:
            metrics[name] = {"n": 0, "diff": None, "decision": life.INSUFFICIENT}
            continue
        yv = cs_["won"].to_numpy(dtype=float)
        metrics[name] = paired_metric(
            name,
            _ll(mf._sigmoid(a_c * cs_["x"].to_numpy(dtype=float)), yv),
            _ll(mf._sigmoid(a_a * as_["x"].to_numpy(dtype=float)), yv),
            cs_["season"],
            cs_["week"],
        )
    consistency["market_evidence"] = {
        "rule": MARKET_EVIDENCE_RULE,
        "active": market_evidence(hold, am, at, act.fg_calibration),
        "candidate": market_evidence(hold, cm, ct, cand.fg_calibration),
    }
    return metrics, consistency


# --- inputs --------------------------------------------------------------------------------


def _workers() -> int:
    raw = os.environ.get(WORKERS_ENV, "").strip()
    try:
        return max(1, int(raw)) if raw else 2
    except ValueError:
        return 2


def _replay_one(args: tuple[int, str, int | None, str | None]) -> pd.DataFrame:
    """One season's replay; ``active_json`` (the active set) is installed first, because a
    spawned worker starts from the in-code constants."""
    from gbsv_nfl.models import pit_replay

    season, cache, max_week, active_json = args
    if active_json is not None:
        reg.install(reg.CoefficientGroups.model_validate_json(active_json))
    return pit_replay.replay_season(season, mode=REPLAY_MODE, cache=Path(cache), max_week=max_week)


def load_inputs(
    work_dir: Path,
    *,
    protocol: RefitProtocol | None = None,
    workers: int | None = None,
    active: reg.CoefficientGroups | None = None,
    log: Callable[[str], None] = logger.info,
) -> RefitInputs:
    """Fetch nflverse, aggregate pbp segments and replay every season (pregame mode)."""
    from gbsv_nfl.providers import nflverse_cache

    protocol = protocol or RefitProtocol()
    workers = workers or _workers()
    cache = work_dir / "nflverse"
    cache.mkdir(parents=True, exist_ok=True)
    nflverse_cache.fetch(nflverse_cache.GAMES, cache / "games.csv")
    games = pd.read_csv(cache / "games.csv", low_memory=False)
    done = games[games["game_type"].isin(GAME_TYPES) & games["result"].notna()]
    season = int(done["season"].max())
    first_fetch = protocol.first_feature_season - 1
    current = {f"pbp_{season}.csv.gz", f"snap_counts_{season}.csv", f"injuries_{season}.csv"}
    current |= {"qbr_week_level.csv.gz", "ngs_passing.csv.gz"}
    manifest = nflverse_cache.build_cache(
        cache, first_fetch, season, refresh=lambda name: name in current, log=log
    )
    paths = {s: cache / f"pbp_{s}.csv.gz" for s in range(protocol.first_feature_season, season + 1)}
    by_season = refit_common.load_segment_rows(paths, workers=workers)
    rows = [r for s in sorted(by_season) for r in by_season[s]]
    pbp_ids = {str(r[1]) for r in by_season[season]}
    week = last_complete_week(games, pbp_ids, season)
    if week is None:
        season -= 1
        week = last_complete_week(games, {str(r[1]) for r in by_season[season]}, season)
        if week is None:
            raise ValueError(f"season {season} has no fully completed week")
    log(f"refit cutoff season={season} week={week}")
    active_json = None if active is None else active.model_dump_json()
    jobs = [
        (s, str(cache), week if s == season else None, active_json)
        for s in range(protocol.first_train_season, season + 1)
    ]
    if workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as pool:
            frames = list(pool.map(_replay_one, jobs))
    else:
        frames = [_replay_one(j) for j in jobs]
    replay = pd.concat(frames, ignore_index=True)
    return RefitInputs(
        games=games,
        replay=replay,
        segment_rows=rows,
        cutoff=(season, week),
        digests={"nflverse_manifest": manifest, "replay_rows": len(replay)},
    )


# --- run -----------------------------------------------------------------------------------


def write_candidate(
    store: reg.RegistryStore, candidate: reg.CoefficientSet, evaluation: Mapping[str, Any]
) -> dict[str, Any]:
    """Immutable coefficients.json + evaluation.json, then the latest-candidate pointer."""
    data = reg.canonical_bytes(candidate)
    life.write_immutable(store, reg.coefficients_blob(candidate.version), data)
    life.write_immutable(
        store, reg.evaluation_blob(candidate.version), reg.canonical_bytes(_jsonable(evaluation))
    )
    latest = {
        "version": candidate.version,
        "created_at_utc": candidate.created_at_utc.isoformat(),
        "sha256": reg.sha256_hex(data),
        "evaluation_path": reg.evaluation_blob(candidate.version),
        "active_version_at_evaluation": evaluation["active_version"],
        "promotable": bool(evaluation["gate"]["promotable"]),
        "reasons": list(evaluation["gate"]["reasons"]),
    }
    store.upload_blob(reg.LATEST_CANDIDATE_BLOB, reg.canonical_bytes(latest))
    return latest


def run_refit(
    store: reg.RegistryStore,
    *,
    work_dir: Path,
    now: datetime | None = None,
    loader: Callable[[Path, reg.CoefficientGroups], RefitInputs] | None = None,
    protocol: RefitProtocol | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """One shadow refit: candidate + evaluation into the registry; promotion only if
    ``GBSV_NFL_REFIT_AUTO_PROMOTE=true`` and the gate passed."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    active, active_sha = life.active_set(store)
    if active.version != reg.BASELINE_VERSION:
        reg.install(active.groups)  # the replay runs on the active set
    if loader is None:

        def loader(d: Path, groups: reg.CoefficientGroups) -> RefitInputs:
            return load_inputs(d, protocol=protocol, workers=workers, active=groups)

    inputs = loader(work_dir, active.groups)
    candidate, evaluation = build_candidate(inputs, active, active_sha, now=now, protocol=protocol)
    latest = write_candidate(store, candidate, evaluation)
    summary: dict[str, Any] = {
        **latest,
        "active_version": active.version,
        "changed_groups": evaluation["changed_groups"],
        "metric_decisions": evaluation["gate"]["metric_decisions"],
        "auto_promote": life.auto_promote_enabled(),
        "promoted": False,
    }
    if life.auto_promote_enabled() and latest["promotable"]:
        life.promote(
            store, candidate.version, actor="refit_job:auto_promote", reason=REFIT_PROTOCOL_ID
        )
        summary["promoted"] = True
    logger.info("MODEL_REFIT_RESULT %s", json.dumps(summary, sort_keys=True, default=str))
    return summary
