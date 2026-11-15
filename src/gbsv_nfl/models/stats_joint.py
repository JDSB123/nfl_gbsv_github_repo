"""Feature builders for the joint stats-only model (mirrors research feature definitions).

All inputs are completed-game stats strictly before the target week; no market data.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gbsv_nfl.models.qb_identity import QbIdentityIndex, full_name_key
from gbsv_nfl.models.stats_joint_coefs import (
    ENET_COEFS,
    ENET_INTERCEPT,
    STACK,
    TOTAL_V3,
    UNIT_LAMBDA,
    UNIT_LOOKBACK_WEEKS,
    UNIT_TAU_WEEKS,
)

QB_WINDOW_WEEKS = 40
QB_EPA_SHRINK, QB_EPA_MISSING = 150.0, -0.1
QBR_PRIOR, QBR_SHRINK = 50.0, 150.0
NGS_SHRINK, TTT_CENTER = 200.0, 2.8
QB_CHANGE_ELO = 60.0
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
# Metrics whose matchup terms carry nonzero elastic-net weight.
UNIT_FEATURES = ("epa", "sr", "pass_epa", "rush_epa", "expl", "sack", "st_epa")


def _t(team: str) -> str:
    return _ALIASES.get(team, team)


@dataclass(frozen=True, slots=True)
class JointInputs:
    """Optional joint-model sources. Empty sequences mean "source unavailable"."""

    units: Sequence[Any] = ()
    qbr: Sequence[Any] = ()
    ngs: Sequence[Any] = ()
    depth: Sequence[Any] = ()
    missing: tuple[str, ...] = field(default=())
    # Team -> normalized names (``qb_name_key``) of QBs listed Out/Doubtful; team -> depth QBs.
    qb_out: Mapping[str, frozenset[str]] = field(default_factory=dict)
    depth_qbs: Mapping[str, Sequence[str]] = field(default_factory=dict)
    qb_out_by_week: Mapping[int, Mapping[str, frozenset[str]]] = field(default_factory=dict)
    qb_source_week: int | None = None
    qb_status_available: bool = True
    # Team -> QB name key -> unavailability evidence labels ("source:status"), audit only.
    qb_status_sources: Mapping[str, Mapping[str, Sequence[str]]] = field(default_factory=dict)


_SUFFIX = re.compile(r"\s+(jr|sr|ii|iii|iv|v)\.?$", re.IGNORECASE)


def qb_epa_key(name: str | None) -> str:
    """Full-name key; abbreviated names require ``QbIdentityIndex`` to resolve safely."""
    return full_name_key(name)


def qb_change_flags(
    history: Sequence[Any],
    targets: Sequence[Any],
    *,
    identity: QbIdentityIndex | None = None,
) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]]]:
    """Starter not among the team's last 6 starters (needs >= 4 known starts).

    Returns flags per target game_id and per history game (same order as ``history``).
    History is chronological. Historical flags use only the identity observations
    available at that point; a current-target index cannot rewrite older flags.
    """
    seen: dict[str, list[tuple[str | None, str | None]]] = {}
    hist_flags: list[tuple[int, int]] = []

    def flag(team: str, qb: str | None, player_id: str | None, index: QbIdentityIndex) -> int:
        hs = [
            key for name, pid in seen.get(team, []) if (key := index.resolve(name, pid)) is not None
        ]
        key = index.resolve(qb, player_id)
        return int(key is not None and len(hs) >= 4 and key not in hs[-6:])

    known: set[tuple[str | None, str | None]] = set()
    observed: list[tuple[str | None, str | None]] = []
    historical_identity = QbIdentityIndex(())
    for g in history:
        h, a = _t(g.home), _t(g.away)
        hid, aid = getattr(g, "home_qb_id", None), getattr(g, "away_qb_id", None)
        changed = False
        for pair in ((g.home_qb, hid), (g.away_qb, aid)):
            if pair not in known:
                known.add(pair)
                observed.append(pair)
                changed = True
        if changed:
            historical_identity = QbIdentityIndex(observed)
        hist_flags.append(
            (
                flag(h, g.home_qb, hid, historical_identity),
                flag(a, g.away_qb, aid, historical_identity),
            )
        )
        for team, qb, pid in ((h, g.home_qb, hid), (a, g.away_qb, aid)):
            if g.completed:
                seen.setdefault(team, []).append((qb, pid))
    target_identities: dict[tuple[int, int], QbIdentityIndex] = {}
    if identity is None:
        for week in sorted({(g.season, g.week) for g in targets}):
            for g in targets:
                if (g.season, g.week) != week:
                    continue
                for side in ("home", "away"):
                    pair = (getattr(g, f"{side}_qb", None), getattr(g, f"{side}_qb_id", None))
                    if pair not in known:
                        known.add(pair)
                        observed.append(pair)
            target_identities[week] = QbIdentityIndex(observed)
    out = {
        g.game_id: (
            flag(
                _t(g.home),
                g.home_qb,
                getattr(g, "home_qb_id", None),
                identity or target_identities[(g.season, g.week)],
            ),
            flag(
                _t(g.away),
                g.away_qb,
                getattr(g, "away_qb_id", None),
                identity or target_identities[(g.season, g.week)],
            ),
        )
        for g in targets
    }
    return out, hist_flags


def elo_with_qb(
    history: Sequence[Any],
    flags: Sequence[tuple[int, int]],
    *,
    k: float,
    hfa: float,
    revert: float,
) -> dict[str, float]:
    """538-style Elo whose expected margin includes the QB-change adjustment (research ``elo``)."""
    ratings: dict[str, float] = {}
    last = None
    for g, (qh, qa) in zip(history, flags, strict=True):
        if g.season != last:
            ratings = {t: 1505 + (v - 1505) * (1 - revert) for t, v in ratings.items()}
            last = g.season
        h, a = _t(g.home), _t(g.away)
        rh, ra = ratings.get(h, 1505.0), ratings.get(a, 1505.0)
        dr = rh - ra + (0 if g.neutral else hfa) - QB_CHANGE_ELO * qh + QB_CHANGE_ELO * qa
        if not g.completed:
            continue
        m = (g.home_score or 0) - (g.away_score or 0)
        p = 1 / (1 + 10 ** (-dr / 400))
        w = 1.0 if m > 0 else 0.5 if m == 0 else 0.0
        mult = math.log(abs(m) + 1) * 2.2 / ((dr if m > 0 else -dr) * 0.001 + 2.2)
        d = k * mult * (w - p)
        ratings[h], ratings[a] = rh + d, ra - d
    return ratings


def unit_matchups(
    units: Iterable[Any], wi: Mapping[tuple[int, int], int], now: int, teams: Sequence[str]
) -> Callable[[str, str], dict[str, float]] | None:
    """Opp-adjusted, recency-weighted (lam 15 / tau 6) unit ratings -> matchup features."""
    idx = {t: i for i, t in enumerate(teams)}
    k = len(teams)
    rows = [
        u
        for u in units
        if (u.season, u.week) in wi
        and now - UNIT_LOOKBACK_WEEKS <= wi[(u.season, u.week)] < now
        and _t(u.offense) in idx
        and _t(u.defense) in idx
    ]
    coefs: dict[str, np.ndarray] = {}
    for metric in UNIT_FEATURES:
        sel = [u for u in rows if getattr(u, metric) is not None]
        if len(sel) < 100:
            return None
        x = np.zeros((len(sel), 2 * k + 1))
        for r, u in enumerate(sel):
            x[r, idx[_t(u.offense)]] = 1
            x[r, k + idx[_t(u.defense)]] = 1
        x[:, 2 * k] = 1
        w = np.array([math.exp(-(now - wi[(u.season, u.week)]) / UNIT_TAU_WEEKS) for u in sel])
        y = np.array([float(getattr(u, metric)) for u in sel])
        pen = np.diag([UNIT_LAMBDA] * (2 * k) + [1e-6])
        coefs[metric] = np.linalg.solve(x.T @ (x * w[:, None]) + pen, x.T @ (w * y))

    def features(home: str, away: str) -> dict[str, float]:
        h, a = idx[_t(home)], idx[_t(away)]
        out: dict[str, float] = {}
        for metric, b in coefs.items():
            hm = float(b[h] + b[k + a])
            am = float(b[a] + b[k + h])
            out[f"{metric}_hm"], out[f"{metric}_am"] = hm, am
            out[f"{metric}_d"], out[f"{metric}_s"] = hm - am, hm + am
        return out

    return features


def _window(rows: Iterable[Any], wi: Mapping[tuple[int, int], int], now: int) -> list[Any]:
    return [
        r
        for r in rows
        if (r.season, r.week) in wi and now - QB_WINDOW_WEEKS <= wi[(r.season, r.week)] < now
    ]


def qb_epa_by_name(
    qb_eff: Iterable[Any],
    wi: Mapping[tuple[int, int], int],
    now: int,
    *,
    identity: QbIdentityIndex | None = None,
) -> Any:
    prior = [q for q in qb_eff if (q.season, q.week) in wi and wi[(q.season, q.week)] < now]
    identity = identity or QbIdentityIndex((q.passer, getattr(q, "passer_id", None)) for q in prior)
    by: dict[str, list[Any]] = {}
    for q in prior:
        key = identity.resolve(q.passer, getattr(q, "passer_id", None))
        if key is not None:
            rows = by.setdefault(key, [])
            if now - wi[(q.season, q.week)] <= QB_WINDOW_WEEKS:
                rows.append(q)

    def value(name: str | None, player_id: str | None = None) -> float:
        key = identity.resolve(name, player_id)
        if key is None or key not in by:
            return QB_EPA_MISSING
        rows = by[key]
        num = float(sum(q.qb_epa_sum for q in rows))
        return num / (float(sum(q.dropbacks for q in rows)) + QB_EPA_SHRINK)

    return value


def qbr_trailing(qbr: Iterable[Any], wi: Mapping[tuple[int, int], int], now: int) -> Any:
    all_rows = _window(qbr, wi, now)
    keyed: dict[tuple[str, str], list[Any]] = {}
    for r in all_rows:
        keyed.setdefault((r.team, r.name_key), []).append(r)

    def value(team: str, name: str | None) -> float:
        key = full_name_key(name)
        rows = keyed.get((_t(team), key))
        if rows is None:
            rows = [r for (tt, kk), v in keyed.items() if kk == key for r in v] or None
        if rows is None:
            return QBR_PRIOR
        wsum = float(sum(r.qb_plays for r in rows))
        num = float(sum(r.qbr_total * r.qb_plays for r in rows))
        return (num + QBR_PRIOR * QBR_SHRINK) / (wsum + QBR_SHRINK)

    return value


def ngs_ttt(ngs: Iterable[Any], wi: Mapping[tuple[int, int], int], now: int) -> Any:
    rows = list(ngs)
    keys = {r.name_key for r in rows}
    by: dict[str, list[Any]] = {}
    for r in _window(rows, wi, now):
        by.setdefault(r.name_key, []).append(r)

    def value(name: str | None) -> float:
        key = (name or "").lower()
        for ch in (" ", ".", "'", "-"):
            key = key.replace(ch, "")
        if key not in keys:
            return 0.0
        sel = by.get(key, [])
        att = float(sum(r.attempts for r in sel))
        num = float(sum((r.time_to_throw - TTT_CENTER) * r.attempts for r in sel))
        return num / (att + NGS_SHRINK)

    return value


def depth_changes(
    depth: Iterable[Any], first_gameday: Mapping[tuple[int, int], str]
) -> Callable[[int, int, str], int]:
    """Offensive starters added vs the previous week's depth chart (latest snapshot before
    the week's first kickoff date)."""
    snaps: dict[str, dict[str, set[str]]] = {}
    for d in depth:
        snaps.setdefault(d.team, {}).setdefault(d.date, set()).update(d.players)

    def starters(season: int, week: int, team: str) -> set[str] | None:
        gd = first_gameday.get((season, week))
        dates = [dt for dt in snaps.get(team, {}) if gd is not None and dt < gd]
        if not dates:
            return None
        return snaps[team][max(dates)] or None

    def change(season: int, week: int, team: str) -> int:
        team = _t(team)
        cur = starters(season, week, team)
        prev = None
        for pw in range(week - 1, 0, -1):
            prev = starters(season, pw, team)
            if prev:
                break
        return len(cur - prev) if cur and prev else 0

    return change


def joint_margin(features: Mapping[str, float], v4_margin: float) -> tuple[float, float]:
    """Return (stacked margin, elastic-net margin)."""
    enet = ENET_INTERCEPT + sum(c * features.get(name, 0.0) for name, c in ENET_COEFS.items())
    return STACK["intercept"] + STACK["enet"] * enet + STACK["v4"] * v4_margin, enet


def v3_total(features: Mapping[str, float]) -> float:
    return TOTAL_V3["intercept"] + sum(
        c * features.get(name, 0.0) for name, c in TOTAL_V3.items() if name != "intercept"
    )


def qb_name_key(name: str | None) -> str:
    return re.sub(r"[^a-z]", "", _SUFFIX.sub("", (name or "").strip()).lower())


def nflverse_qb_out(
    injuries: Iterable[Any], *, season: int, week: int, require_exact_week: bool = False
) -> dict[str, frozenset[str]]:
    """Unavailable QBs from fresh team reports; exclude stale weeks when requested."""
    latest: dict[str, int] = {}
    rows = [
        r for r in injuries
        if r.season == season and (r.week == week if require_exact_week else r.week <= week)
    ]
    for r in rows:
        team = _t(str(getattr(r, "team_id", None) or getattr(r, "team", "")))
        latest[team] = max(latest.get(team, 0), r.week)
    out: dict[str, set[str]] = {}
    for r in rows:
        team = _t(str(getattr(r, "team_id", None) or getattr(r, "team", "")))
        status = str(getattr(r, "report_status", "")).strip().lower()
        if r.week == latest[team] and r.position == "QB" and status in {
            "out", "doubtful", "injured reserve", "reserve/injured", "ir"
        }:
            key = qb_name_key(getattr(r, "full_name", None))
            if key:
                out.setdefault(team, set()).add(key)
    return {t: frozenset(v) for t, v in out.items()}


def resolve_qb(
    team: str,
    scheduled: str | None,
    qb_out: Mapping[str, frozenset[str]],
    depth_qbs: Mapping[str, Sequence[str]],
) -> tuple[str | None, str | None]:
    """Return an eligible QB, or None if the unavailable starter has no cleared backup."""
    team = _t(team)
    out = qb_out.get(team, frozenset())
    if not scheduled or qb_name_key(scheduled) not in out:
        return scheduled, None
    for name in depth_qbs.get(team, ()):
        if qb_name_key(name) not in out and qb_name_key(name) != qb_name_key(scheduled):
            return name, scheduled
    return None, scheduled
