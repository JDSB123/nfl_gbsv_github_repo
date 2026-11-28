"""Player-value roster strength: snap value of a team's unavailable regular contributors.

Owner decision 2026-11-19 6:17 PM CST: enabled live even though it FAILED the acceptance
test (docs/audits/ROSTER_STRENGTH_2026-11-19.md). Fit uses the leakage-free variant: roster
status from the prior week's nflverse roster (no game-day revisions). Revert by setting
``GBSV_ROSTER_STRENGTH_ENABLED=0`` (default on).

Per team, before (season, week): contributors are non-QB players with snaps in the team's
last 6 games this season; value = position weight x mean snap share over the player's last
6 appearances. A contributor is unavailable when the week's injury report lists him Out or
Doubtful, his current ESPN team-roster entry carries a reserve designation (IR, PUP, NFI,
suspended), or he is no longer on the ESPN team roster. Without an ESPN roster for a team only
the injury report counts. Home margin adjustment = COEF x (home value - away value).
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from gbsv_nfl.providers.nflverse_snap_counts import POSITION_WEIGHTS, _team

MODEL_ID = "roster_strength_snap_value_prior_week_v1"
# Walk-forward ridge (alpha 1000) fit on 2017-2025 jointly with the v1 residual features,
# feature = home - away unavailable snap value (prior-week roster status).
COEF = -0.426
LOOKBACK_GAMES = 6
ACCEPTANCE = "FAILED"
RESERVE_DESIGNATIONS = frozenset(
    {
        "injured reserve",
        "ir",
        "reserve/injured",
        "pup",
        "physically unable to perform",
        "reserve/pup",
        "suspended",
        "suspension",
        "reserve/suspended",
        "non-football injury",
        "reserve/non-football injury",
        "nfi",
    }
)
_UNAVAILABLE_REPORT = frozenset({"Out", "Doubtful"})


def enabled() -> bool:
    return os.environ.get("GBSV_ROSTER_STRENGTH_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _key(name: str | None) -> str:
    from gbsv_nfl.models.stats_residual import roster_key

    return roster_key(name)


def roster_status(roster: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Name key -> ``on`` / ``ir`` from one ESPN team roster (parse_espn_team_roster rows)."""
    out: dict[str, str] = {}
    for athlete in roster:
        key = _key(athlete.get("full_name"))
        if not key:
            continue
        labels = [str(i.get("status") or "") for i in athlete.get("injuries") or []]
        labels.append(str(athlete.get("status") or ""))
        reserve = any(label.strip().lower() in RESERVE_DESIGNATIONS for label in labels)
        out[key] = "ir" if reserve or out.get(key) == "ir" else "on"
    return out


def unavailable_value(
    snaps: Iterable[Any],
    injuries: Iterable[Any],
    status: Mapping[str, str] | None,
    *,
    team: str,
    season: int,
    week: int,
) -> dict[str, float]:
    """``{"value", "ir", "gone", "injured", "base"}`` snap value for ``team`` before ``week``."""
    from gbsv_nfl.models.stats_residual import _GROUP_OF

    team = _team(team)
    rows = [r for r in snaps if _team(r.team) == team and (r.season, r.week) < (season, week)]
    current = sorted({r.week for r in rows if r.season == season})[-LOOKBACK_GAMES:]
    res = {"value": 0.0, "ir": 0.0, "gone": 0.0, "injured": 0.0, "base": 0.0}
    if not current:
        return res
    hist: dict[str, list[tuple[tuple[int, int], float]]] = defaultdict(list)
    pos: dict[str, str] = {}
    contrib: set[str] = set()
    for r in rows:
        k = _key(r.player_key)
        hist[k].append(((r.season, r.week), r.share))
        pos.setdefault(k, str(r.position).upper())
        if r.season == season and r.week in current and r.share > 0:
            contrib.add(k)
    out_keys: set[str] = set()
    for inj in injuries:
        inj_team = _team(str(getattr(inj, "team_id", None) or getattr(inj, "team", "")))
        if (
            inj_team == team
            and inj.season == season
            and inj.week == week
            and str(inj.report_status) in _UNAVAILABLE_REPORT
        ):
            out_keys.add(_key(getattr(inj, "full_name", None)))
    for k in contrib:
        p = pos.get(k, "")
        if p == "QB" or p not in _GROUP_OF:
            continue
        shares = [s for _, s in sorted(hist[k])[-LOOKBACK_GAMES:]]
        v = POSITION_WEIGHTS.get(p, 0.3) * sum(shares) / len(shares)
        res["base"] += v
        if k in out_keys:
            kind = "injured"
        elif status is None:
            continue
        else:
            kind = {"ir": "ir", "on": ""}.get(status.get(k, "gone"), "gone")
            if not kind:
                continue
        res[kind] += v
        res["value"] += v
    return {k: round(v, 4) for k, v in res.items()}


def margin_adjustment(home: Mapping[str, float], away: Mapping[str, float]) -> float:
    return COEF * (float(home["value"]) - float(away["value"]))
