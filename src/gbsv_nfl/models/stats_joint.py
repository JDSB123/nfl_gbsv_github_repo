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


_SUFFIX = re.compile(r"\s+(jr|sr|ii|iii|iv|v)\.?$", re.IGNORECASE)


def qb_epa_key(name: str | None) -> str:
    """Research ``qbfeat.key`` (last token after '.' then ' ', lowercased), except that a
    generational suffix is stripped first: research mapped every "Jr." QB to one empty key."""
    if not name:
        return ""
    name = _SUFFIX.sub("", name.strip())
    return name.split(".")[-1].split(" ")[-1].lower()


def qb_change_flags(
    history: Sequence[Any], targets: Sequence[Any]
) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]]]:
    """Starter not among the team's last 6 starters (needs >= 4 known starts).

    Returns flags per target game_id and per history game (same order as ``history``).
    """
    seen: dict[str, list[str]] = {}
    hist_flags: list[tuple[int, int]] = []

    def flag(team: str, qb: str | None) -> int:
        hs = seen.get(team, [])
        return int(bool(qb) and len(hs) >= 4 and qb not in hs[-6:])

    for g in history:
        h, a = _t(g.home), _t(g.away)
        hist_flags.append((flag(h, g.home_qb), flag(a, g.away_qb)))
        for team, qb in ((h, g.home_qb), (a, g.away_qb)):
            if qb and g.completed:
                seen.setdefault(team, []).append(qb)
    out = {g.game_id: (flag(_t(g.home), g.home_qb), flag(_t(g.away), g.away_qb)) for g in targets}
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


def qb_epa_by_name(qb_eff: Iterable[Any], wi: Mapping[tuple[int, int], int], now: int) -> Any:
    by: dict[str, list[Any]] = {}
    keys: set[str] = set()
    for q in qb_eff:
        key = qb_epa_key(q.passer)
        keys.add(key)
        by.setdefault(key, [])
    for q in _window(qb_eff, wi, now):
        by[qb_epa_key(q.passer)].append(q)

    def value(name: str | None) -> float:
        key = qb_epa_key(name)
        if not key or key not in keys:
            return QB_EPA_MISSING
        rows = by[key]
        num = float(sum(q.qb_epa_sum for q in rows))
        return num / (float(sum(q.dropbacks for q in rows)) + QB_EPA_SHRINK)

    return value


def qbr_trailing(qbr: Iterable[Any], wi: Mapping[tuple[int, int], int], now: int) -> Any:
    all_rows = list(qbr)
    keyed: dict[tuple[str, str], list[Any]] = {}
    for r in all_rows:
        keyed.setdefault((r.team, r.name_key), []).append(r)
    win = {id(r) for r in _window(all_rows, wi, now)}

    def value(team: str, name: str | None) -> float:
        key = re.sub(r"[^a-z]", "", name.lower().split(" ")[-1]) if name else ""
        rows = keyed.get((_t(team), key))
        if rows is None:
            rows = [r for (tt, kk), v in keyed.items() if kk == key for r in v] or None
        if rows is None:
            return QBR_PRIOR
        rows = [r for r in rows if id(r) in win]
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
    injuries: Iterable[Any], *, season: int, week: int
) -> dict[str, frozenset[str]]:
    """Team -> QBs Out/Doubtful on the team's latest report at or before ``week``."""
    latest: dict[str, int] = {}
    rows = [r for r in injuries if r.season == season and r.week <= week]
    for r in rows:
        team = _t(str(getattr(r, "team_id", None) or getattr(r, "team", "")))
        latest[team] = max(latest.get(team, 0), r.week)
    out: dict[str, set[str]] = {}
    for r in rows:
        team = _t(str(getattr(r, "team_id", None) or getattr(r, "team", "")))
        if r.week == latest[team] and r.position == "QB" and r.report_status in {"Out", "Doubtful"}:
            out.setdefault(team, set()).add(qb_name_key(getattr(r, "full_name", None)))
    return {t: frozenset(v) for t, v in out.items()}


def resolve_qb(
    team: str,
    scheduled: str | None,
    qb_out: Mapping[str, frozenset[str]],
    depth_qbs: Mapping[str, Sequence[str]],
) -> tuple[str | None, str | None]:
    """Return (effective QB, replaced QB or None). A starter listed Out/Doubtful is replaced
    by the highest depth-chart QB not also listed out."""
    team = _t(team)
    out = qb_out.get(team, frozenset())
    if not scheduled or qb_name_key(scheduled) not in out:
        return scheduled, None
    for name in depth_qbs.get(team, ()):
        if qb_name_key(name) not in out and qb_name_key(name) != qb_name_key(scheduled):
            return name, scheduled
    return scheduled, None
