"""Stats-only NFL ensemble predictor.

Market lines (spread_line, total_line, moneylines, odds observations) are NEVER inputs.
Inputs: completed game scores (prior + current season), rest days, roof/temp/wind.
Components: 538-style Elo, ridge Massey (least squares), Poisson attack/defense.
Ensemble -> normal Monte Carlo for score / spread / total / win probability.
Market is attached afterwards *only* as a comparison (edge, cover/over probabilities).
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from gbsv_nfl.models import elo as elo_v2
from gbsv_nfl.models import stats_joint, stats_joint_coefs, stats_qb_adjust, total_recal
from gbsv_nfl.models.qb_identity import QB_IDENTITY_VERSION, QbIdentityIndex
from gbsv_nfl.models.stats_joint import JointInputs
from gbsv_nfl.models.stats_joint_coefs import JOINT_TOTAL_SD

MODEL_ID = "stats_ensemble_v4"
JOINT_PUBLIC_ID = "stats_ensemble_v5_joint"
# Tuned on 2016-2022 walk-forward only (see docs/audits/stats_ensemble_v2_tuning.md).
MARGIN_SD = 11.75  # calibrated by win log-loss on 2016-2022
# Elo lives in gbsv_nfl.models.elo (elo_v2 params, tuned on 2005-2022).
RIDGE_LAMBDA, RIDGE_TAU_WEEKS = 5.0, 10.0
POISSON_LAMBDA, POISSON_TAU_WEEKS = 100.0, 8.0
LOOKBACK_WEEKS = 60
# Ridge stack (alpha=100, fit 2016-2022), raw-scale coefficients on component home margins.
# v3 stack adds pbp opp-adjusted EPA / success-rate matchups and starting-QB EPA/dropback
# (alpha=100, fit 2016-2022; 2023-25 holdout margin MAE 10.161 vs v2 10.227).
STACK_MARGIN_PBP = {
    "intercept": 0.26621,
    "elo": 0.27636,
    "massey": 0.22228,
    "offdef": 0.17168,
    "poisson": 0.24145,
    "epa": -5.37025,
    "sr": 37.7801,
    "qb_epa": 10.83396,
}
# v4 adds pre-game availability: position/snap-weighted injury impact and snap continuity
# (nflverse injuries + snap counts; alpha=100, fit 2016-2022;
# 2023-25 holdout margin MAE 10.128 vs v3 10.161).
# Refit in-repo: gbsv_nfl.models.joint_refit (standardized penalty, raw-scale coefficients).
STACK_MARGIN_AVAIL = {
    "intercept": 0.34602,
    "elo": 0.20579,
    "massey": 0.24162,
    "offdef": 0.19234,
    "poisson": 0.21534,
    "epa": -3.80131,
    "sr": 39.64699,
    "qb_epa": 10.55901,
    "injury": -1.18489,
    "continuity": 5.7322,
}
EFF_LAMBDA, EFF_TAU_WEEKS, QB_LOOKBACK_WEEKS, QB_SHRINK_DROPBACKS = 5.0, 20.0, 40, 150.0
STACK_MARGIN = {
    "intercept": -0.1176,
    "elo": 0.41664,
    "massey": 0.29699,
    "offdef": 0.25337,
    "poisson": 0.20305,
}
TOTAL_SD = 10.0
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}


@dataclass(frozen=True, slots=True)
class GameRow:
    game_id: str
    season: int
    week: int
    home: str
    away: str
    home_score: int | None = None
    away_score: int | None = None
    home_rest: int = 7
    away_rest: int = 7
    neutral: bool = False
    roof: str | None = None
    temp: float | None = None
    wind: float | None = None
    home_qb: str | None = None
    away_qb: str | None = None
    div_game: bool = False
    gameday: str | None = None  # ET kickoff date YYYY-MM-DD
    venue: str | None = None  # nflverse stadium id (elo_v2 travel / time zone)
    home_qb_id: str | None = None  # nflverse GSIS ID, also present on PBP passer rows
    away_qb_id: str | None = None

    @property
    def completed(self) -> bool:
        return self.home_score is not None and self.away_score is not None


def _t(team: str) -> str:
    return _ALIASES.get(team, team)


def _weights(history: list[GameRow], season: int) -> np.ndarray:
    return np.array([1.0 if g.season == season else 0.35 for g in history])


def _massey(
    history: list[GameRow], teams: list[str], season: int, lam: float = 8.0
) -> tuple[dict[str, float], float]:
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    x = np.zeros((len(history), n + 1))
    y = np.array([(g.home_score or 0) - (g.away_score or 0) for g in history], dtype=float)
    for k, g in enumerate(history):
        x[k, idx[_t(g.home)]] = 1
        x[k, idx[_t(g.away)]] = -1
        x[k, n] = 0 if g.neutral else 1
    w = _weights(history, season)
    a = x.T @ (x * w[:, None]) + lam * np.diag([1.0] * n + [0.01])
    b = np.linalg.solve(a, x.T @ (w * y))
    return {t: float(b[idx[t]]) for t in teams}, float(b[n])


def _poisson(
    history: list[GameRow], teams: list[str], season: int, lam: float = 3.0, iters: int = 40
) -> tuple[dict[str, float], dict[str, float], float, float]:
    w = _weights(history, season)
    hs = np.array([g.home_score or 0 for g in history], float)
    as_ = np.array([g.away_score or 0 for g in history], float)
    hi = [_t(g.home) for g in history]
    ai = [_t(g.away) for g in history]
    att = dict.fromkeys(teams, 0.0)
    dfn = dict.fromkeys(teams, 0.0)
    c, hfa = math.log(22.0), 0.05
    base = lam * math.exp(c)
    for _ in range(iters):
        for t in teams:
            sc = ex = al = ex2 = 0.0
            for k in range(len(history)):
                if hi[k] == t:
                    sc += hs[k] * w[k]
                    ex += math.exp(c + hfa - dfn[ai[k]]) * w[k]
                    al += as_[k] * w[k]
                    ex2 += math.exp(c + att[ai[k]]) * w[k]
                elif ai[k] == t:
                    sc += as_[k] * w[k]
                    ex += math.exp(c - dfn[hi[k]]) * w[k]
                    al += hs[k] * w[k]
                    ex2 += math.exp(c + hfa + att[hi[k]]) * w[k]
            att[t] = math.log((sc + base) / (ex + base))
            dfn[t] = -math.log((al + base) / (ex2 + base))
    return att, dfn, c, hfa


def _decay_design(
    history: list[GameRow], targets: list[GameRow], teams: list[str], tau: float
) -> tuple[list[GameRow], Any, dict[str, int]]:
    order = sorted({(g.season, g.week) for g in history} | {(g.season, g.week) for g in targets})
    wi = {k: i for i, k in enumerate(order)}
    now = max(wi[(g.season, g.week)] for g in targets)
    keep = [g for g in history if now - wi[(g.season, g.week)] <= LOOKBACK_WEEKS]
    w = np.array([math.exp(-(now - wi[(g.season, g.week)]) / tau) for g in keep])
    idx = {t: i for i, t in enumerate(teams)}
    return keep, w, idx


def _offdef(
    history: list[GameRow],
    targets: list[GameRow],
    teams: list[str],
    lam: float = RIDGE_LAMBDA,
    tau: float = RIDGE_TAU_WEEKS,
    poisson: bool = False,
) -> Any:
    """Points: mu + off_team - def_opp + hfa*home; linear ridge or Poisson GLM (IRLS)."""
    keep, w, idx = _decay_design(history, targets, teams, tau)
    n, k = len(keep), len(teams)
    x = np.zeros((2 * n, 2 * k + 2))
    y = np.zeros(2 * n)
    for r, g in enumerate(keep):
        h, a, hf = idx[_t(g.home)], idx[_t(g.away)], 0 if g.neutral else 1
        x[r, h], x[r, k + a], x[r, 2 * k], y[r] = 1, -1, hf, g.home_score or 0
        x[n + r, a], x[n + r, k + h], y[n + r] = 1, -1, g.away_score or 0
    x[:, 2 * k + 1] = 1
    ww = np.r_[w, w]
    pen = np.diag([lam] * (2 * k) + [1e-3, 1e-6])
    if not poisson:
        b = np.linalg.solve(x.T @ (x * ww[:, None]) + pen, x.T @ (ww * y))
    else:
        b = np.r_[np.zeros(2 * k), 0.05, math.log(22.0)]
        for _ in range(8):
            mu = np.exp(x @ b)
            z = x @ b + (y - mu) / mu
            wt = ww * mu
            b = np.linalg.solve(x.T @ (x * wt[:, None]) + pen, x.T @ (wt * z))

    def pts(home: str, away: str, neutral: bool) -> tuple[float, float]:
        h, a, hf = idx[_t(home)], idx[_t(away)], 0 if neutral else 1
        eh = b[2 * k + 1] + b[h] - b[k + a] + b[2 * k] * hf
        ea = b[2 * k + 1] + b[a] - b[k + h]
        return (math.exp(eh), math.exp(ea)) if poisson else (float(eh), float(ea))

    return pts


def _massey_decay(
    history: list[GameRow],
    targets: list[GameRow],
    teams: list[str],
    lam: float = RIDGE_LAMBDA,
    tau: float = RIDGE_TAU_WEEKS,
) -> tuple[dict[str, float], float]:
    keep, w, idx = _decay_design(history, targets, teams, tau)
    k = len(teams)
    x = np.zeros((len(keep), k + 1))
    y = np.array([(g.home_score or 0) - (g.away_score or 0) for g in keep], float)
    for r, g in enumerate(keep):
        x[r, idx[_t(g.home)]], x[r, idx[_t(g.away)]], x[r, k] = 1, -1, 0 if g.neutral else 1
    b = np.linalg.solve(x.T @ (x * w[:, None]) + np.diag([lam] * k + [1e-3]), x.T @ (w * y))
    return {t: float(b[idx[t]]) for t in teams}, float(b[k])


def _efficiency_matchups(
    team_eff: list[Any], targets: list[GameRow], history: list[GameRow], teams: list[str]
) -> Any:
    """Opp-adjusted offense/defense EPA and success-rate ridge (decayed). Returns fn(h, a)."""
    order = sorted(
        {(g.season, g.week) for g in history}
        | {(g.season, g.week) for g in targets}
        | {(e.season, e.week) for e in team_eff}
    )
    wi = {k: i for i, k in enumerate(order)}
    now = max(wi[(g.season, g.week)] for g in targets)
    rows = [
        e
        for e in team_eff
        if wi[(e.season, e.week)] < now
        and now - wi[(e.season, e.week)] <= LOOKBACK_WEEKS
        and _t(e.offense) in teams
        and _t(e.defense) in teams
    ]
    if len(rows) < 50:
        return None
    idx = {t: i for i, t in enumerate(teams)}
    k = len(teams)
    x = np.zeros((len(rows), 2 * k + 1))
    for r, e in enumerate(rows):
        x[r, idx[_t(e.offense)]] = 1
        x[r, k + idx[_t(e.defense)]] = 1
    x[:, 2 * k] = 1
    w = np.array(
        [math.exp(-(now - wi[(e.season, e.week)]) / EFF_TAU_WEEKS) * e.plays / 60 for e in rows]
    )
    pen = np.diag([EFF_LAMBDA] * (2 * k) + [1e-6])
    a = x.T @ (x * w[:, None]) + pen
    be = np.linalg.solve(a, x.T @ (w * np.array([e.epa_mean for e in rows])))
    bs = np.linalg.solve(a, x.T @ (w * np.array([e.success_rate for e in rows])))

    def matchup(home: str, away: str) -> tuple[float, float]:
        h, a_ = idx[_t(home)], idx[_t(away)]
        de = (be[h] + be[k + a_]) - (be[a_] + be[k + h])
        ds = (bs[h] + bs[k + a_]) - (bs[a_] + bs[k + h])
        return float(de), float(ds)

    def totals(home: str, away: str) -> tuple[float, float]:
        """Research ``epa_t``/``sr_t``: sum of both matchup terms net of league mean."""
        h, a_ = idx[_t(home)], idx[_t(away)]
        te = (be[h] + be[k + a_] - be[2 * k]) + (be[a_] + be[k + h] - be[2 * k])
        ts = (bs[h] + bs[k + a_] - bs[2 * k]) + (bs[a_] + bs[k + h] - bs[2 * k])
        return float(te), float(ts)

    return matchup, wi, now, totals


def _qb_ratings(qb_eff: list[Any], wi: dict[Any, int], now: int) -> dict[str, float]:
    """Team -> trailing EPA/dropback of the team's most recent starter (most dropbacks)."""
    recent = [q for q in qb_eff if (q.season, q.week) in wi and wi[(q.season, q.week)] < now]
    identity = QbIdentityIndex((q.passer, getattr(q, "passer_id", None)) for q in recent)
    latest: dict[str, tuple[int, int, str]] = {}
    for q in recent:
        key = identity.resolve(q.passer, getattr(q, "passer_id", None))
        if key is None:
            continue
        i = wi[(q.season, q.week)]
        cur = latest.get(_t(q.team))
        if cur is None or (i, q.dropbacks) > (cur[0], cur[1]):
            latest[_t(q.team)] = (i, q.dropbacks, key)
    out = {}
    for team, (_, _, passer) in latest.items():
        rows = [
            q
            for q in recent
            if identity.resolve(q.passer, getattr(q, "passer_id", None)) == passer
            and now - wi[(q.season, q.week)] <= QB_LOOKBACK_WEEKS
        ]
        out[team] = sum(q.qb_epa_sum for q in rows) / (
            sum(q.dropbacks for q in rows) + QB_SHRINK_DROPBACKS
        )
    return out


def _discarded(source: str, qb: str, team: str, joint: JointInputs) -> dict[str, Any]:
    """Audit row for a source whose QB pick was discarded as unavailable."""
    evidence = joint.qb_status_sources.get(team, {}).get(stats_joint.qb_name_key(qb), ())
    return {
        "team": team,
        "source": source,
        "qb": qb,
        "reason": list(evidence) or ["listed unavailable"],
    }


def _joint_context(
    joint: JointInputs | None,
    eff: Any,
    hist: list[GameRow],
    targets: list[GameRow],
    teams: list[str],
    qb_eff: Iterable[Any] | None,
    season: int,
) -> dict[str, Any] | None:
    """Precompute joint-model feature functions, or None (=> v4/v3 fallback)."""
    if joint is None or eff is None or not joint.units:
        return None
    wi, now = eff[1], eff[2]
    units = stats_joint.unit_matchups(joint.units, wi, now, teams)
    if units is None:
        return None
    qb_rows = [
        q for q in (qb_eff or []) if (q.season, q.week) in wi and wi[(q.season, q.week)] < now
    ]
    identity = QbIdentityIndex(
        [
            (getattr(g, f"{side}_qb"), getattr(g, f"{side}_qb_id", None))
            for g in [*hist, *targets]
            for side in ("home", "away")
        ]
        + [(q.passer, getattr(q, "passer_id", None)) for q in qb_rows]
        + [(name, None) for names in joint.depth_qbs.values() for name in names]
    )
    last_qb: dict[str, str | None] = {}
    last_qb_id: dict[str, str | None] = {}
    for g in hist:
        if g.home_qb or g.home_qb_id:
            last_qb[_t(g.home)] = g.home_qb
            last_qb_id[_t(g.home)] = g.home_qb_id
        if g.away_qb or g.away_qb_id:
            last_qb[_t(g.away)] = g.away_qb
            last_qb_id[_t(g.away)] = g.away_qb_id
    names: dict[str, tuple[str | None, str | None]] = {}
    ids: dict[str, tuple[str | None, str | None]] = {}
    overrides: dict[str, list[str]] = {}
    qb_blockers: dict[str, list[str]] = {}
    resolution: dict[str, dict[str, str]] = {}
    sources_discarded: dict[str, list[dict[str, Any]]] = {}
    eff_targets: list[GameRow] = []
    for g in targets:
        pair = []
        pair_ids = []
        blockers: list[str] = []
        week_out = (
            joint.qb_out_by_week.get(g.week, {}) if joint.qb_out_by_week else joint.qb_out
        )
        for team, sched, sched_id in (
            (g.home, g.home_qb, g.home_qb_id),
            (g.away, g.away_qb, g.away_qb_id),
        ):
            known = bool(sched or sched_id)
            name = sched if known else last_qb.get(_t(team))
            player_id = sched_id if known else last_qb_id.get(_t(team))
            if not name and player_id:
                name = identity.full_name_for_id(player_id)
            team_id = _t(team)
            out_keys = week_out.get(team_id, frozenset())
            source = "nflverse_schedule" if known else "last_start"
            qb, replaced = stats_joint.resolve_qb(team, name, week_out, joint.depth_qbs)
            depth = joint.depth_qbs.get(team_id, ())
            discarded: list[dict[str, Any]] = []
            depth_conflict = False
            if replaced:
                # The named QB is IR/Out/PUP/suspended/inactive: discard that pick and
                # use the first healthy depth-chart QB (``resolve_qb``).
                discarded.append(_discarded(source, replaced, team_id, joint))
                for depth_name in depth:
                    if qb is not None and stats_joint.qb_name_key(
                        depth_name
                    ) == stats_joint.qb_name_key(qb):
                        break
                    if stats_joint.qb_name_key(depth_name) in out_keys:
                        discarded.append(_discarded("depth_chart", depth_name, team_id, joint))
                method = (
                    f"depth_chart_healthy_qb_after_unavailable_{source}"
                    if qb is not None
                    else "unresolved_no_healthy_qb"
                )
            else:
                depth_conflict = bool(
                    qb is not None
                    and joint.qb_source_week == g.week
                    and depth
                    and stats_joint.qb_name_key(qb) != stats_joint.qb_name_key(depth[0])
                )
                method = source if qb is not None else "unresolved_no_qb_source"
                if depth_conflict and stats_joint.qb_name_key(depth[0]) in out_keys:
                    # Depth QB1 is unavailable: discard the depth pick; the healthy
                    # scheduled QB is uncontradicted.
                    discarded.append(_discarded("depth_chart", depth[0], team_id, joint))
                    method = f"{source}_depth_qb1_unavailable"
                    depth_conflict = False
            if depth_conflict:
                # Two healthy QBs genuinely conflict (schedule vs current depth QB1).
                # Use depth QB1 in the *score projection*, but a depth chart alone does
                # not confirm a game-day starter: keep the research edge BLOCKED.
                blockers.append(f"{team_id}: scheduled QB conflicts with current depth QB1")
                depth_qb = depth[0]
                overrides.setdefault(g.game_id, []).append(
                    f"{team_id}: schedule QB {qb} -> depth QB1 {depth_qb} (starter unconfirmed)"
                )
                qb, replaced = depth_qb, name
                method = "blocked_healthy_qb_conflict"
            resolution.setdefault(g.game_id, {})[team_id] = method
            if discarded:
                sources_discarded.setdefault(g.game_id, []).extend(discarded)
            pair.append(qb)
            # Never transfer an unavailable or stale scheduled QB's identity ID.
            pair_ids.append(None if replaced else player_id)
            if replaced and not depth_conflict:
                replacement = qb if qb is not None else "UNRESOLVED"
                overrides.setdefault(g.game_id, []).append(
                    f"{team_id}: {replaced} OUT -> {replacement}"
                )
                if qb is None:
                    blockers.append(f"{team_id}: unavailable QB has no cleared replacement")
            elif qb is None:
                blockers.append(f"{team_id}: no usable QB source")
        if joint.qb_source_week == g.week and not joint.qb_status_available:
            blockers.append("current-week QB injury evidence unavailable")
        if blockers:
            qb_blockers[g.game_id] = blockers
        names[g.game_id] = (pair[0], pair[1])
        ids[g.game_id] = (pair_ids[0], pair_ids[1])
        eff_targets.append(
            replace(
                g,
                home_qb=pair[0] if g.home_qb or pair[0] != last_qb.get(_t(g.home)) else None,
                away_qb=pair[1] if g.away_qb or pair[1] != last_qb.get(_t(g.away)) else None,
                home_qb_id=pair_ids[0] if g.home_qb or g.home_qb_id else None,
                away_qb_id=pair_ids[1] if g.away_qb or g.away_qb_id else None,
            )
        )
    target_flags, hist_flags = stats_joint.qb_change_flags(hist, eff_targets, identity=identity)
    elo_model = elo_v2.fit(hist, hist_flags, schedule=targets)
    first_gameday: dict[tuple[int, int], str] = {}
    for g in [*hist, *targets]:
        if g.gameday:
            key = (g.season, g.week)
            first_gameday[key] = min(first_gameday.get(key, g.gameday), g.gameday)
    return {
        "units": units,
        "qb_flags": target_flags,
        "elo_model": elo_model,
        "last_qb": last_qb,
        "names": names,
        "ids": ids,
        "identity": identity,
        "qb_history_keys": {
            identity.resolve(q.passer, getattr(q, "passer_id", None))
            for q in qb_rows
            if q.dropbacks and now - wi[(q.season, q.week)] <= stats_joint.QB_WINDOW_WEEKS
        }
        - {None},
        "overrides": overrides,
        "qb_blockers": qb_blockers,
        "qb_resolution": resolution,
        "qb_sources_discarded": sources_discarded,
        "qb_source_week": joint.qb_source_week,
        "qb_status_available": joint.qb_status_available,
        "qb_epa": stats_joint.qb_epa_by_name(qb_rows, wi, now, identity=identity),
        "qbv_margin": stats_qb_adjust.qb_value_fn(
            qb_rows, wi, now, stats_qb_adjust.MARGIN_HALFLIFE, identity=identity
        ),
        "qbv_total": stats_qb_adjust.qb_value_fn(
            qb_rows, wi, now, stats_qb_adjust.TOTAL_HALFLIFE, identity=identity
        ),
        "backup": stats_qb_adjust.backup_fn(hist, identity=identity),
        "qbr": stats_joint.qbr_trailing(joint.qbr, wi, now),
        "ttt": stats_joint.ngs_ttt(joint.ngs, wi, now),
        "depth": stats_joint.depth_changes(joint.depth, first_gameday),
        "missing": joint.missing,
    }


def _norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def predict(
    games: Iterable[GameRow],
    history: Iterable[GameRow],
    *,
    sims: int = 20000,
    seed: int = 7,
    team_eff: Iterable[Any] | None = None,
    qb_eff: Iterable[Any] | None = None,
    availability: Mapping[tuple[str, str], tuple[float, float]] | None = None,
    joint: JointInputs | None = None,
) -> list[dict[str, Any]]:
    """Predict ``games`` from completed ``history`` (must be strictly before kickoff).

    With ``joint`` sources (and pbp efficiency) the margin is the joint elastic-net + v4 stack
    and the total is the v3 totals ridge; otherwise v4 -> v3 -> v2 fallbacks apply.
    """
    targets = list(games)
    history = list(history)
    weeks = sorted({(g.season, g.week) for g in targets})
    if len(weeks) > 1:  # fit each target week separately (research is per-week walk-forward)
        out_all: list[dict[str, Any]] = []
        for wk in weeks:
            out_all.extend(
                predict(
                    [g for g in targets if (g.season, g.week) == wk],
                    history,
                    sims=sims,
                    seed=seed,
                    team_eff=team_eff,
                    qb_eff=qb_eff,
                    availability=availability,
                    joint=joint,
                )
            )
        order = {g.game_id: i for i, g in enumerate(targets)}
        return sorted(out_all, key=lambda p: order[p["game_id"]])
    hist = sorted((g for g in history if g.completed), key=lambda g: (g.season, g.week))
    if not hist or not targets:
        return []
    season = max(g.season for g in targets)
    hist = [g for g in hist if g.season >= season - (2 if joint is not None else 1)]
    hist_v1 = [g for g in hist if g.season >= season - 1] or hist
    teams = sorted(
        {_t(g.home) for g in hist}
        | {_t(g.away) for g in hist}
        | {_t(g.home) for g in targets}
        | {_t(g.away) for g in targets}
    )
    # elo_v2: MOV/regression/QB/rest/travel inside Elo -> projected spread + win prob.
    elo_target_flags, elo_hist_flags = stats_joint.qb_change_flags(hist, targets)
    elo_model = elo_v2.fit(hist, elo_hist_flags, schedule=targets)
    mr, mh = _massey_decay(hist, targets, teams)
    od = _offdef(hist, targets, teams)
    pg = _offdef(hist, targets, teams, lam=POISSON_LAMBDA, tau=POISSON_TAU_WEEKS, poisson=True)
    att, dfn, c, phfa = _poisson(hist_v1, teams, season)
    eff = None
    qbr: dict[str, float] = {}
    if team_eff:
        eff = _efficiency_matchups(list(team_eff), targets, hist, teams)
        if eff is not None and qb_eff:
            qbr = _qb_ratings(list(qb_eff), eff[1], eff[2])
    jctx = _joint_context(joint, eff, hist, targets, teams, qb_eff, season)
    rng = random.Random(seed)
    out = []
    for g in targets:
        h, a = _t(g.home), _t(g.away)
        hf = 0 if g.neutral else 1
        rest = max(-7, min(7, g.home_rest - g.away_rest)) * 0.15
        indoor = (g.roof or "").lower() in {"dome", "closed"}
        wx = (
            0.0
            if indoor
            else -0.15 * max((g.wind or 0) - 10, 0)
            - (1.5 if g.temp is not None and g.temp < 25 else 0)
        )
        elo_proj = elo_model.project(g, elo_target_flags.get(g.game_id, (0, 0)))
        elo_sp = elo_proj.home_spread_points
        massey_sp = mr[h] - mr[a] + mh * hf
        od_h, od_a = od(h, a, g.neutral)
        pg_h, pg_a = pg(h, a, g.neutral)
        # totals path unchanged from v1 (tuned totals stack did not beat v1 on the 2023-25 holdout)
        mu_h = math.exp(c + phfa * hf + att[h] - dfn[a]) + rest / 2 + wx / 2
        mu_a = math.exp(c + att[a] - dfn[h]) - rest / 2 + wx / 2
        sm = STACK_MARGIN
        spread = (
            sm["intercept"]
            + sm["elo"] * elo_sp
            + sm["massey"] * massey_sp
            + sm["offdef"] * (od_h - od_a)
            + sm["poisson"] * (pg_h - pg_a)
        )
        epa_d = sr_d = qb_d = inj_d = cont_d = None
        joint_info: dict[str, Any] | None = None
        total_sd = TOTAL_SD
        if eff is not None:
            epa_d, sr_d = eff[0](h, a)
            qb_d = qbr.get(h, 0.0) - qbr.get(a, 0.0)
            qb_names: tuple[str | None, str | None] = (None, None)
            qb_ids: tuple[str | None, str | None] = (None, None)
            if jctx is not None:
                qb_names = jctx["names"][g.game_id]
                qb_ids = jctx["ids"][g.game_id]
                qb_vals = (
                    jctx["qb_epa"](qb_names[0], qb_ids[0]),
                    jctx["qb_epa"](qb_names[1], qb_ids[1]),
                )
                qb_d = qb_vals[0] - qb_vals[1]
            sp = STACK_MARGIN_PBP
            spread = (
                sp["intercept"]
                + sp["elo"] * elo_sp
                + sp["massey"] * massey_sp
                + sp["offdef"] * (od_h - od_a)
                + sp["poisson"] * (pg_h - pg_a)
                + sp["epa"] * epa_d
                + sp["sr"] * sr_d
                + sp["qb_epa"] * qb_d
            )
            if availability:
                ih, ch = availability.get((g.game_id, g.home), (0.0, 1.0))
                ia, ca = availability.get((g.game_id, g.away), (0.0, 1.0))
                inj_d, cont_d = ih - ia, ch - ca
                sa_ = STACK_MARGIN_AVAIL
                spread = (
                    sa_["intercept"]
                    + sa_["elo"] * elo_sp
                    + sa_["massey"] * massey_sp
                    + sa_["offdef"] * (od_h - od_a)
                    + sa_["poisson"] * (pg_h - pg_a)
                    + sa_["epa"] * epa_d
                    + sa_["sr"] * sr_d
                    + sa_["qb_epa"] * qb_d
                    + sa_["injury"] * inj_d
                    + sa_["continuity"] * cont_d
                )
            if jctx is not None:
                ih, ch = (availability or {}).get((g.game_id, g.home), (0.0, 1.0))
                ia, ca = (availability or {}).get((g.game_id, g.away), (0.0, 1.0))
                sa_ = STACK_MARGIN_AVAIL
                v4 = (
                    sa_["intercept"]
                    + sa_["elo"] * elo_sp
                    + sa_["massey"] * massey_sp
                    + sa_["offdef"] * (od_h - od_a)
                    + sa_["poisson"] * (pg_h - pg_a)
                    + sa_["epa"] * epa_d
                    + sa_["sr"] * sr_d
                    + sa_["qb_epa"] * qb_d
                    + sa_["injury"] * (ih - ia)
                    + sa_["continuity"] * (ch - ca)
                )
                qh, qa = jctx["qb_flags"].get(g.game_id, (0, 0))
                epa_t, sr_t = eff[3](h, a)
                feats: dict[str, float] = {
                    "elo": jctx["elo_model"].project(g, (qh, qa)).home_spread_points,
                    "massey": massey_sp,
                    "od_m": od_h - od_a,
                    "od_t": od_h + od_a,
                    "po_m": pg_h - pg_a,
                    "po_t": pg_h + pg_a,
                    "epa_m": epa_d,
                    "sr_m": sr_d,
                    "epa_t": epa_t,
                    "sr_t": sr_t,
                    "qb_epa_d": qb_d,
                    "qb_epa_s": qb_vals[0] + qb_vals[1],
                    "inj_d": ih - ia,
                    "cont_d": ch - ca,
                    "cont_s": ch + ca,
                    "qb_h": float(qh),
                    "qb_a": float(qa),
                    "qbr_d": jctx["qbr"](h, qb_names[0]) - jctx["qbr"](a, qb_names[1]),
                    "ttt_d": jctx["ttt"](qb_names[0]) - jctx["ttt"](qb_names[1]),
                    "depth_chg_s": float(
                        jctx["depth"](g.season, g.week, h) + jctx["depth"](g.season, g.week, a)
                    ),
                    "wind": 0.0 if indoor else max((g.wind or 0.0) - 10, 0.0),
                    # Cold feature gated off due to train/serve skew: backtests default to 60°F
                    # (never cold), but live uses forecasts (can be cold). Coefficient ~-1.5 pts.
                    "cold": 0.0,
                    "dome": float(indoor),
                    "div": float(g.div_game),
                }
                feats.update(jctx["units"](h, a))
                spread, enet = stats_joint.joint_margin(feats, v4)
                mu_t = stats_joint.v3_total(feats)
                base_spread, base_total = spread, mu_t
                spread, mu_t, qb_adj = stats_qb_adjust.adjust(
                    spread,
                    mu_t,
                    qb_margin=(
                        jctx["qbv_margin"](qb_names[0], qb_ids[0]),
                        jctx["qbv_margin"](qb_names[1], qb_ids[1]),
                    ),
                    qb_total=(
                        jctx["qbv_total"](qb_names[0], qb_ids[0]),
                        jctx["qbv_total"](qb_names[1], qb_ids[1]),
                    ),
                    backup=(
                        jctx["backup"](h, qb_names[0], qb_ids[0]),
                        jctx["backup"](a, qb_names[1], qb_ids[1]),
                    ),
                )
                pre_recal_total = mu_t
                recal_offset = total_recal.offset(
                    g.season, g.week, identity_version=QB_IDENTITY_VERSION
                )
                mu_t = mu_t + recal_offset
                scale = mu_t / max(mu_h + mu_a, 1e-6)
                mu_h, mu_a = mu_h * scale, mu_a * scale
                total_sd = JOINT_TOTAL_SD
                joint_info = {
                    "model_id": stats_joint_coefs.JOINT_MODEL_ID,
                    "elastic_net_margin": round(enet, 3),
                    "v4_margin": round(v4, 3),
                    "stacked_margin": round(base_spread, 3),
                    "v3_total": round(base_total, 2),
                    "pre_qb_adjust_margin": round(base_spread, 3),
                    "qb_adjust": {
                        "model_id": stats_qb_adjust.QB_ADJUST_ID,
                        # Identity stacks since 2026-11-29 (ADR_MODEL_FIXES_ROUND2): the
                        # served margin/total equal the base; QB inputs below have weight 0.
                        "stack_rule": stats_qb_adjust.STACK_RULE,
                        "stack_status": stats_qb_adjust.STACK_STATUS,
                        "margin": round(spread, 3),
                        "total": round(pre_recal_total, 2),
                        **{k: round(v, 4) for k, v in qb_adj.items()},
                    },
                    "total_recal": {
                        "model_id": total_recal.TOTAL_RECAL_ID,
                        "status": (
                            "APPLIED"
                            if QB_IDENTITY_VERSION == total_recal.RESIDUAL_SEED_IDENTITY_VERSION
                            else "UNAVAILABLE_INCOMPATIBLE_QB_IDENTITY"
                        ),
                        "residual_identity_version": total_recal.RESIDUAL_SEED_IDENTITY_VERSION,
                        "pre_recal_total": round(pre_recal_total, 2),
                        "offset": round(recal_offset, 3),
                        "total": round(mu_t, 2),
                    },
                    "qb_names": list(qb_names),
                    "qb_identity_version": QB_IDENTITY_VERSION,
                    "qb_identity": [
                        {
                            **jctx["identity"].describe(name, pid),
                            "trailing_epa_available": (
                                jctx["identity"].resolve(name, pid) in jctx["qb_history_keys"]
                            ),
                        }
                        for name, pid in zip(qb_names, qb_ids, strict=True)
                    ],
                    "coefficient_validation": "requires_revalidation_after_identity_fix",
                    "qb_overrides": jctx["overrides"].get(g.game_id, []),
                    "qb_blockers": jctx["qb_blockers"].get(g.game_id, []),
                    "qb_resolution_method": jctx["qb_resolution"].get(g.game_id, {}),
                    "qb_sources_discarded": jctx["qb_sources_discarded"].get(g.game_id, []),
                    "qb_source_week": jctx["qb_source_week"],
                    "qb_status_available": jctx["qb_status_available"],
                    "missing_sources": list(jctx["missing"]),
                    "features": {k: round(v, 5) for k, v in sorted(feats.items())},
                }
        total = mu_h + mu_a
        hw = tie = 0
        hs_sum = as_sum = 0.0
        margins: list[float] = []
        totals: list[float] = []
        for _ in range(sims):
            m = rng.gauss(spread, MARGIN_SD)
            t = rng.gauss(total, total_sd)
            sh = max(round((t + m) / 2), 0)
            sa = max(round((t - m) / 2), 0)
            hs_sum += sh
            as_sum += sa
            hw += sh > sa
            tie += sh == sa
            margins.append(sh - sa)
            totals.append(sh + sa)
        out.append(
            {
                "model_id": MODEL_ID if joint_info is None else JOINT_PUBLIC_ID,
                "game_id": g.game_id,
                "market_inputs_used": market_inputs_used((joint_info or {}).get("features") or {}),
                "components": {
                    "elo": {
                        "model_id": "elo_v2",
                        **elo_proj.as_dict(),
                    },
                    "massey": {
                        "home_margin": round(massey_sp, 2),
                        "home_win_prob": round(_norm_cdf(massey_sp / MARGIN_SD), 4),
                    },
                    "offdef_ridge": {
                        "home_margin": round(od_h - od_a, 2),
                        "total": round(od_h + od_a, 2),
                    },
                    "poisson_glm": {
                        "home_margin": round(pg_h - pg_a, 2),
                        "total": round(pg_h + pg_a, 2),
                    },
                    "pbp_efficiency": None
                    if epa_d is None or sr_d is None or qb_d is None
                    else {
                        "epa_matchup": round(epa_d, 4),
                        "success_rate_matchup": round(sr_d, 4),
                        "qb_epa_per_dropback_diff": round(qb_d, 4),
                    },
                    "joint": joint_info,
                    "availability": None
                    if inj_d is None or cont_d is None
                    else {
                        "injury_impact_diff": round(inj_d, 4),
                        "snap_continuity_diff": round(cont_d, 4),
                    },
                    "poisson": {
                        "home_points": round(mu_h, 2),
                        "away_points": round(mu_a, 2),
                        "home_margin": round(mu_h - mu_a, 2),
                        "total": round(mu_h + mu_a, 2),
                    },
                },
                "ensemble": {
                    "home_points": round(hs_sum / sims, 1),
                    "away_points": round(as_sum / sims, 1),
                    "home_margin": round(spread, 2),
                    "home_spread": round(-spread, 1),
                    "total": round(total, 1),
                    "home_win_prob": (
                        round((hw + 0.5 * tie) / sims, 4)
                        if joint_info is None
                        else round(calibrated_home_win_prob(spread), 4)
                    ),
                    "home_win_prob_sim": round((hw + 0.5 * tie) / sims, 4),
                    "home_win_prob_method": (
                        "sim_margin_sd" if joint_info is None else WIN_CAL_METHOD
                    ),
                    "sims": sims,
                },
                "adjustments": {"rest_pts": round(rest, 2), "weather_total_pts": round(wx, 2)},
                "_margins": margins,
                "_totals": totals,
            }
        )
    return out


# Platt win-probability calibration on the joint home margin, fit on 2018-2022 games
# only (see docs/audits/STATS_IMPROVEMENT_2026-10-21.md). The N(margin, 11.75) sim was
# overconfident out of sample (2026 wk1-6: 52-57% predicted -> ~40-44% actual).
# Brier 2023-25 0.2216 -> 0.2207; 2026 wk1-6 0.2277 -> 0.2263.
WIN_CAL_A, WIN_CAL_B = 0.128357, -0.035295
WIN_CAL_METHOD = "platt_margin_2018_2022"


def calibrated_home_win_prob(home_margin: float) -> float:
    return 1 / (1 + math.exp(-(WIN_CAL_A * home_margin + WIN_CAL_B)))


def _platt(edge: float, c: dict[str, float]) -> float:
    return 1 / (1 + math.exp(-(c["a"] * edge / c["sd"] + c["b"])))


MARKET_INPUT_MARKERS = (
    "market",
    "spread_line",
    "total_line",
    "moneyline",
    "vegas",
    "implied",
    "novig",
    "no_vig",
    "close_line",
    "open_line",
)


def market_inputs_used(features: dict[str, Any]) -> bool:
    """True when any model input is a sportsbook-derived feature (computed, not asserted)."""
    return any(any(m in str(k).lower() for m in MARKET_INPUT_MARKERS) for k in features)


def attach_market_comparison(
    pred: dict[str, Any], home_spread: float | None, total: float | None
) -> dict[str, Any]:
    """Compare a stats-only prediction to posted lines.

    Raw Monte Carlo probabilities are used only for lean determination (not published).
    Platt-shrunk probabilities are diagnostics only (``platt_diagnostics``); the board
    preview's Normal projection probabilities feed display and fire. The legacy
    ``calibrated`` key aliases ``platt_diagnostics`` for older consumers.
    """
    margins = pred.pop("_margins", [])
    totals = pred.pop("_totals", [])
    cmp: dict[str, Any] = {"home_spread": home_spread, "total": total}
    if home_spread is not None and margins:
        n = len(margins)
        cover = sum(m + home_spread > 0 for m in margins) / n
        push = sum(m + home_spread == 0 for m in margins) / n
        cmp.update(
            push_prob=round(push, 4),
            spread_edge_pts=round(pred["ensemble"]["home_margin"] + home_spread, 2),
            spread_lean="HOME" if cover > (1 - cover - push) else "AWAY",
        )
    if total is not None and totals:
        n = len(totals)
        over = sum(t > total for t in totals) / n
        under = sum(t < total for t in totals) / n
        cmp.update(
            total_edge_pts=round(pred["ensemble"]["total"] - total, 2),
            total_lean="OVER" if over > under else "UNDER",
        )
    if pred.get("components", {}).get("joint") is not None:
        platt: dict[str, Any] = {
            "method": stats_joint_coefs.CAL_METHOD,
            "role": "diagnostics_only",
            "note": "Shrunk cover/over probs; board display/fire use Normal projection.",
        }
        if "spread_edge_pts" in cmp:
            platt["home_cover_prob"] = round(
                _platt(cmp["spread_edge_pts"], stats_joint_coefs.CAL_COVER), 4
            )
        if "total_edge_pts" in cmp:
            platt["over_prob"] = round(_platt(cmp["total_edge_pts"], stats_joint_coefs.CAL_OVER), 4)
        platt["slopes"] = {
            "cover_a": stats_joint_coefs.CAL_COVER["a"],
            "over_a": stats_joint_coefs.CAL_OVER["a"],
        }
        cmp["platt_diagnostics"] = platt
        cmp["calibrated"] = platt  # backward-compatible alias
    # spread_lean / total_lean are the projection's direction vs the line, not a value call.
    # A market whose live calibration slope is 0 carries no value signal (ADR_CALIBRATION_SHRINK).
    cmp["lean_basis"] = "projection_vs_line"
    cmp["value_signal_status"] = {
        market: "CALIBRATED" if cal["a"] > 0 else stats_joint_coefs.NO_SIGNAL_STATUS
        for market, cal in (
            ("spread", stats_joint_coefs.CAL_COVER),
            ("total", stats_joint_coefs.CAL_OVER),
        )
    }
    pred["market_comparison"] = cmp
    pred["staking_policy"] = "PASS_GATE_NOT_MET"
    return pred
