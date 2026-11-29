"""QB-form and value-weighted-absence margin residual on top of stats_ensemble_v5_joint.

Stats only; market lines are never inputs. All inputs are strictly prior to the target
week. Features (home minus away):

* ``qcp`` / ``qepa``: the projected starter's recency-weighted CPOE and EPA/dropback over
  his own games with >= 10 dropbacks (EWM, half-life 8 games, across teams).
* ``qlow``: starter has < 200 known prior dropbacks (low-sample flag).
* ``tcp``: team passing CPOE, EWM half-life 6 team games.
* ``ol``..``db``: sum over Out/Doubtful non-QB players of their trailing 6-appearance
  average snap share, by position group.
* ``dep`` (research only, not served): roster departures (traded/released). Players who
  played for the club in its last 6 games this season but whose point-in-time nflverse weekly
  roster row shows them gone, valued like ``injury_impact`` (position weight x trailing
  6-appearance snap share). The 2026-11-19 refit found no out-of-sample skill (the base
  ``cont_d`` snap-continuity term already prices most of it), so it is not in ``FEATURES``.

Sign policy. The joint base margin already penalises Out/Doubtful players through
``inj_d`` (position weight x snap share x a fitted coefficient), so the absence groups here
are a *correction* to that prior, not a standalone effect. Coefficients are fit with upper
bounds (``ABSENCE_UPPER_BOUNDS``) so base + residual can never make a team's own missing
players raise its margin (equivalently: an opponent's absences can never hurt the opponent's
rival). Departures have no base term, so their coefficient is bounded at <= 0.
See docs/audits/RESIDUAL_REFIT_2026-11-19.md.

Coefficients are fit by ``scripts/research/stats_improvement_20261021/live_residual_backtest.py``
using this module's feature code; see docs/audits/STATS_IMPROVEMENT_2026-10-21.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from gbsv_nfl.models import stats_ensemble, stats_joint_coefs
from gbsv_nfl.models.qb_identity import QbIdentityIndex
from gbsv_nfl.providers.nflverse_rosters import OFF_TEAM_STATUSES
from gbsv_nfl.providers.nflverse_snap_counts import POSITION_WEIGHTS, STATUS_WEIGHTS, player_key

QB_HALFLIFE_GAMES = 8.0
TEAM_HALFLIFE_GAMES = 6.0
MIN_GAME_DROPBACKS = 10
LOW_SAMPLE_DROPBACKS = 200
SNAP_APPEARANCES = 6
ABSENT_STATUSES = frozenset({"Out", "Doubtful"})
GROUPS = ("ol", "rec", "rb", "dl", "lb", "db")
FEATURES = ("qcp", "qepa", "qlow", "tcp", *GROUPS)
# Research-only roster-departure feature (see docs/audits/RESIDUAL_REFIT_2026-11-19.md):
# computed by ``departures`` for backtests, not served until it shows out-of-sample skill.
RESEARCH_FEATURES = (*FEATURES, "dep")
MODEL_ID = "qb_cpoe_injury_residual_v1"
DEPARTURE_WINDOW_GAMES = 6
MIN_ROSTER_SIZE = 40
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
_GROUP_OF = {
    **dict.fromkeys(("T", "G", "C", "OL", "OT", "OG"), "ol"),
    **dict.fromkeys(("WR", "TE"), "rec"),
    **dict.fromkeys(("RB", "FB"), "rb"),
    **dict.fromkeys(("DE", "DT", "NT", "DL"), "dl"),
    **dict.fromkeys(("LB", "OLB", "ILB", "MLB"), "lb"),
    **dict.fromkeys(("CB", "S", "SS", "FS", "DB"), "db"),
}


def base_injury_points_per_unit(
    stack: Mapping[str, float], v4: Mapping[str, float], enet_coefs: Mapping[str, float]
) -> float:
    """Margin points the joint base removes per unit of a team's ``injury_impact`` (Out = 1.0
    x position weight x snap share): stacked v4 injury term + elastic-net ``inj_d`` term.
    Recomputed by ``coefficient_registry`` when a registry coefficient set is installed."""
    return -(stack["v4"] * v4["injury"] + stack["enet"] * enet_coefs.get("inj_d", 0.0))


BASE_INJURY_POINTS_PER_UNIT = base_injury_points_per_unit(
    stats_joint_coefs.STACK, stats_ensemble.STACK_MARGIN_AVAIL, stats_joint_coefs.ENET_COEFS
)
_MIN_BASE_STATUS = min(STATUS_WEIGHTS[s] for s in ABSENT_STATUSES)


def absence_upper_bounds(base_points: float) -> dict[str, float]:
    """Raw-unit upper bounds on residual coefficients for a given base injury penalty."""
    return {
        **{
            g: base_points
            * _MIN_BASE_STATUS
            * min(POSITION_WEIGHTS.get(p, 0.3) for p, grp in _GROUP_OF.items() if grp == g)
            for g in GROUPS
        },
        "dep": 0.0,
    }


# Raw-unit upper bounds on residual coefficients: the smallest base penalty any Out/Doubtful
# player in the group receives, so the combined effect of an own absence is always <= 0.
ABSENCE_UPPER_BOUNDS: dict[str, float] = absence_upper_bounds(BASE_INJURY_POINTS_PER_UNIT)

# Live-code fit on 2017-2025 rows (alpha tuned on 2019-2022 folds). Walk-forward check:
# 2026 wk1-6 margin MAE 9.684 -> 9.531, winner 57.0% -> 63.4%; 2023-25 10.213 -> 10.182.
COEFS_V1: dict[str, Any] = {
    "alpha": 1000,
    "fit_rows": "2017-2025",
    "fill": {
        "qcp_side": 0.8150965966651503,
        "qepa_side": 0.0714743751763119,
        "tcp_side": 0.3159738422122018,
    },
    "mu": {
        "qcp": -0.06968789048536227,
        "qepa": -0.00019220478855942765,
        "qlow": 0.0016038492381716118,
        "tcp": 0.01648233287337147,
        "ol": -0.010453622026196204,
        "rec": -0.005015370221865812,
        "rb": -0.002006816359262229,
        "dl": -0.010015771184175364,
        "lb": -0.008395950280673619,
        "db": -0.015171144079123228,
    },
    "sd": {
        "qcp": 5.437989135536017,
        "qepa": 0.21191304721283086,
        "qlow": 0.4855545969816017,
        "tcp": 4.335631920716677,
        "ol": 0.6304027034353888,
        "rec": 0.517524669093971,
        "rb": 0.2281160776858276,
        "dl": 0.3684693093858641,
        "lb": 0.43555222620122785,
        "db": 0.6293617773543851,
    },
    "beta": {
        "qcp": -0.3463712486341533,
        "qepa": -0.6204558418274082,
        "qlow": -0.07503455603021401,
        "tcp": -0.026611716108595054,
        "ol": 0.24461467042869314,
        "rec": -0.45006581723391503,
        "rb": -0.3379325977051113,
        "dl": -0.13606937868284869,
        "lb": -0.3378791882971682,
        "db": -0.06303378302684853,
    },
}
COEFS: dict[str, Any] | None = COEFS_V1


def _ewm(values: list[float], halflife: float) -> float | None:
    if not values:
        return None
    decay = 0.5 ** (1.0 / halflife)
    num = den = 0.0
    for value in values:  # oldest -> newest
        num, den = num * decay + value, den * decay + 1.0
    return num / den


def qb_form(
    qb_eff: Iterable[Any],
    wi: Mapping[tuple[int, int], int],
    now: int,
    *,
    identity: QbIdentityIndex | None = None,
) -> Any:
    """Return ``value(name, player_id) -> (cpoe, epa, dropbacks)`` from games before ``now``."""
    prior = [
        q
        for q in qb_eff
        if (q.season, q.week) in wi and wi[(q.season, q.week)] < now and q.dropbacks
    ]
    identity = identity or QbIdentityIndex((q.passer, getattr(q, "passer_id", None)) for q in prior)
    games: dict[str, list[tuple[int, Any]]] = {}
    for q in prior:
        key = identity.resolve(q.passer, getattr(q, "passer_id", None))
        if key is not None:
            games.setdefault(key, []).append((wi[(q.season, q.week)], q))
    state: dict[str, tuple[float | None, float | None, float]] = {}
    for key, rows in games.items():
        rows.sort(key=lambda r: r[0])
        kept = [q for _, q in rows if q.dropbacks >= MIN_GAME_DROPBACKS]
        cp = [q.cpoe_sum / q.cpoe_n for q in kept if getattr(q, "cpoe_n", 0)]
        ep = [q.qb_epa_sum / q.dropbacks for q in kept]
        state[key] = (
            _ewm(cp, QB_HALFLIFE_GAMES),
            _ewm(ep, QB_HALFLIFE_GAMES),
            float(sum(q.dropbacks for q in kept)),
        )

    def value(name: str | None, player_id: str | None = None) -> tuple[Any, Any, float]:
        key = identity.resolve(name, player_id)
        return state.get(key, (None, None, 0.0)) if key is not None else (None, None, 0.0)

    return value


def team_cpoe(qb_eff: Iterable[Any], wi: Mapping[tuple[int, int], int], now: int) -> Any:
    """team -> EWM (half-life 6 games) of per-game team CPOE, games before ``now``."""
    acc: dict[tuple[str, int], list[float]] = {}
    for q in qb_eff:
        idx = wi.get((q.season, q.week))
        if idx is None or idx >= now or not getattr(q, "cpoe_n", 0):
            continue
        a = acc.setdefault((_ALIASES.get(q.team, q.team), idx), [0.0, 0.0])
        a[0] += q.cpoe_sum
        a[1] += q.cpoe_n
    per_team: dict[str, list[tuple[int, float]]] = {}
    for (team, idx), (s, n) in acc.items():
        per_team.setdefault(team, []).append((idx, s / n))
    out = {
        t: _ewm([v for _, v in sorted(rows)], TEAM_HALFLIFE_GAMES) for t, rows in per_team.items()
    }

    def lookup(team: str) -> float | None:
        return out.get(_ALIASES.get(team, team))

    return lookup


def group_absences(
    snaps: Iterable[Any], injuries: Iterable[Any], *, team: str, season: int, week: int
) -> dict[str, float]:
    """Snap-share-weighted Out/Doubtful absences (non-QB) by position group."""
    team = _ALIASES.get(team, team)
    history: dict[str, list[tuple[tuple[int, int], float]]] = {}
    for r in snaps:
        if _ALIASES.get(r.team, r.team) == team and (r.season, r.week) < (season, week):
            history.setdefault(r.player_key, []).append(((r.season, r.week), r.share))
    out = dict.fromkeys(GROUPS, 0.0)
    seen: set[str] = set()
    for inj in injuries:
        inj_team = str(getattr(inj, "team_id", None) or getattr(inj, "team", ""))
        inj_team = _ALIASES.get(inj_team, inj_team)
        if inj_team != team or inj.season != season or inj.week != week:
            continue
        if str(inj.report_status) not in ABSENT_STATUSES:
            continue
        group = _GROUP_OF.get(str(inj.position).upper())
        key = player_key(getattr(inj, "full_name", None))
        if group is None or not key or key in seen:
            continue
        seen.add(key)
        rows = sorted(history.get(key, []))[-SNAP_APPEARANCES:]
        if rows:
            out[group] += sum(s for _, s in rows) / len(rows)
    return out


_SUFFIXES = ("iii", "ii", "iv", "jr", "sr")


def roster_key(name: str | None) -> str:
    """Name key shared by snap counts and weekly rosters (``player_key`` minus Jr./III...)."""
    key = player_key(name)
    for suffix in _SUFFIXES:
        if key.endswith(suffix) and len(key) > len(suffix) + 3:
            return key[: -len(suffix)]
    return key


class RosterIndex:
    """Point-in-time club membership from nflverse weekly roster rows.

    A departure needs positive evidence in a snapshot at or before the target week (never a
    later one): the player's latest row is with another club, or carries an off-team status
    (cut/traded/retired) for this club. A player with no rows (data gap) or whose name key
    sits on two clubs in the same week (ambiguous) is never counted.
    """

    def __init__(self, rows: Iterable[Any]) -> None:
        sizes: dict[tuple[str, int, int], int] = {}
        hist: dict[tuple[str, int], list[tuple[int, str, bool]]] = {}
        teams_by_week: dict[tuple[str, int, int], set[str]] = {}
        for r in rows:
            team = _ALIASES.get(r.team, r.team)
            season, week = int(r.season), int(r.week)
            off = str(r.status).upper() in OFF_TEAM_STATUSES
            key = roster_key(r.full_name)
            hist.setdefault((key, season), []).append((week, team, off))
            if not off:
                sizes[(team, season, week)] = sizes.get((team, season, week), 0) + 1
                teams_by_week.setdefault((key, season, week), set()).add(team)
        self._weeks: dict[tuple[str, int], list[int]] = {}
        for (team, season, week), n in sizes.items():
            if n >= MIN_ROSTER_SIZE:
                self._weeks.setdefault((team, season), []).append(week)
        self._ambiguous = {(k, s) for (k, s, _), t in teams_by_week.items() if len(t) > 1}
        self._hist = {k: sorted(v) for k, v in hist.items()}

    def snapshot_week(self, team: str, season: int, week: int) -> int | None:
        weeks = [w for w in self._weeks.get((_ALIASES.get(team, team), season), []) if w <= week]
        return max(weeks) if weeks else None

    def departed(self, key: str, team: str, season: int, week: int) -> bool:
        """True when the latest row at or before ``week`` shows ``key`` gone from ``team``."""
        team = _ALIASES.get(team, team)
        key = roster_key(key)
        if (key, season) in self._ambiguous:
            return False
        rows = [r for r in self._hist.get((key, season), []) if r[0] <= week]
        if not rows or not any(t == team for _, t, _ in rows):
            return False
        last_week = rows[-1][0]
        latest = [(t, off) for w, t, off in rows if w == last_week]
        if any(t == team and not off for t, off in latest):
            return False
        return any(t != team and not off for t, off in latest) or any(
            t == team and off for t, off in latest
        )


def departures(
    snaps: Iterable[Any],
    rosters: RosterIndex | None,
    injuries: Iterable[Any],
    *,
    team: str,
    season: int,
    week: int,
) -> tuple[float | None, list[dict[str, Any]]]:
    """Value of baseline contributors no longer on the club's roster before (season, week).

    Contributors are non-QB players with snaps for ``team`` in its last 6 games of
    ``season`` strictly before ``week``. A contributor is departed when his latest
    weekly-roster row at or before ``week`` shows him with another club or cut/traded/retired
    from this one. Players on this week's Out/Doubtful list are left to the injury groups.
    Value is ``POSITION_WEIGHTS`` x trailing 6-appearance snap share, as for
    ``injury_impact``. Returns ``(None, [])`` when no roster snapshot is available.
    """
    team = _ALIASES.get(team, team)
    if rosters is None:
        return None, []
    ws = rosters.snapshot_week(team, season, week)
    if ws is None:
        return None, []
    rows = [
        r
        for r in snaps
        if _ALIASES.get(r.team, r.team) == team and (r.season, r.week) < (season, week)
    ]
    games = sorted({r.week for r in rows if r.season == season})[-DEPARTURE_WINDOW_GAMES:]
    window = set(games)
    history: dict[str, list[tuple[tuple[int, int], float]]] = {}
    position: dict[str, str] = {}
    contributors: set[str] = set()
    for r in rows:
        history.setdefault(r.player_key, []).append(((r.season, r.week), r.share))
        position.setdefault(r.player_key, str(r.position).upper())
        if r.season == season and r.week in window and r.share > 0:
            contributors.add(r.player_key)
    injured = set()
    for inj in injuries:
        inj_team = str(getattr(inj, "team_id", None) or getattr(inj, "team", ""))
        if (
            _ALIASES.get(inj_team, inj_team) == team
            and inj.season == season
            and inj.week == week
            and str(inj.report_status) in ABSENT_STATUSES
        ):
            injured.add(player_key(getattr(inj, "full_name", None)))
    total = 0.0
    gone: list[dict[str, Any]] = []
    for key in sorted(contributors - injured):
        pos = position.get(key, "")
        if pos not in _GROUP_OF or pos == "QB" or not rosters.departed(key, team, season, ws):
            continue
        recent = sorted(history[key])[-SNAP_APPEARANCES:]
        value = POSITION_WEIGHTS.get(pos, 0.3) * sum(s for _, s in recent) / len(recent)
        total += value
        gone.append({"player": key, "position": pos, "value": round(value, 4)})
    return total, gone


def features(
    home: tuple[Any, Any, float],
    away: tuple[Any, Any, float],
    home_tcp: float | None,
    away_tcp: float | None,
    home_abs: Mapping[str, float],
    away_abs: Mapping[str, float],
    fill: Mapping[str, float],
    home_dep: float | None = None,
    away_dep: float | None = None,
) -> dict[str, float]:
    """Home-minus-away feature vector; missing QB/team values use the fitted medians.

    ``dep`` is added only when departure values are passed (research backtests)."""

    def f(v: Any, k: str) -> float:
        return float(fill[k]) if v is None else float(v)

    out = {
        "qcp": f(home[0], "qcp_side") - f(away[0], "qcp_side"),
        "qepa": f(home[1], "qepa_side") - f(away[1], "qepa_side"),
        "qlow": float(home[2] < LOW_SAMPLE_DROPBACKS) - float(away[2] < LOW_SAMPLE_DROPBACKS),
        "tcp": f(home_tcp, "tcp_side") - f(away_tcp, "tcp_side"),
        **{g: float(home_abs.get(g, 0.0)) - float(away_abs.get(g, 0.0)) for g in GROUPS},
    }
    if home_dep is not None or away_dep is not None:  # research-only departure feature
        out["dep"] = float(home_dep or 0.0) - float(away_dep or 0.0)
    return out


def absence_sign_violations(
    base_points: float, coefs: Mapping[str, Any] | None = None
) -> dict[str, dict[str, float]]:
    """Groups whose served residual coefficient breaks the sign policy for a base penalty.

    The residual ``COEFS`` are fixed; their absence coefficients were fit under bounds derived
    from the base ``inj_d`` penalty. A base with a smaller penalty (another joint coefficient
    set) lowers the bounds, and a residual coefficient above its bound would make a team's own
    Out/Doubtful players *raise* its margin. ``{}`` means the combined effect stays <= 0.
    """
    raw = raw_coefficients(coefs)
    bounds = absence_upper_bounds(base_points)
    out: dict[str, dict[str, float]] = {}
    for group, bound in bounds.items():
        if group in raw and raw[group] > bound:
            out[group] = {"raw_coefficient": raw[group], "upper_bound": bound}
    return out


def margin_adjustment(feats: Mapping[str, float], coefs: Mapping[str, Any] | None = None) -> float:
    """Ridge residual (standardized, no intercept) added to the joint home margin."""
    c = COEFS if coefs is None else coefs
    if not c:
        return 0.0
    return float(
        sum(c["beta"][k] * (feats.get(k, 0.0) - c["mu"][k]) / c["sd"][k] for k in c["beta"])
    )


def raw_coefficients(coefs: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Margin points per raw feature unit (standardized beta / sd)."""
    c = COEFS if coefs is None else coefs
    return {k: float(c["beta"][k]) / float(c["sd"][k]) for k in c["beta"]} if c else {}


def absence_terms(
    feats: Mapping[str, float], inj_d: float | None, coefs: Mapping[str, Any] | None = None
) -> dict[str, float | None]:
    """Home-margin points from absences: base ``inj_d`` term, residual groups, departures."""
    raw = raw_coefficients(coefs)
    base = None if inj_d is None else -BASE_INJURY_POINTS_PER_UNIT * float(inj_d)
    resid = sum(raw.get(g, 0.0) * float(feats.get(g, 0.0)) for g in GROUPS)
    dep = raw.get("dep", 0.0) * float(feats.get("dep", 0.0))
    return {
        "base_injury_margin": None if base is None else round(base, 3),
        "residual_absence_margin": round(resid, 3),
        "departure_margin": round(dep, 3),
        "net_absence_margin": None if base is None else round(base + resid + dep, 3),
    }


def apply_to_prediction(
    pred: dict[str, Any],
    adj: float,
    feats: Mapping[str, float],
    calibrate: Any,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Shift the joint home margin by ``adj`` (totals unchanged) before market comparison."""
    ens = pred.get("ensemble") or {}
    if ens.get("home_margin") is None:
        return pred
    margin = float(ens["home_margin"]) + adj
    ens["home_margin"] = round(margin, 2)
    ens["home_spread"] = round(-margin, 1)
    if ens.get("home_points") is not None and ens.get("away_points") is not None:
        ens["home_points"] = round(float(ens["home_points"]) + adj / 2, 1)
        ens["away_points"] = round(float(ens["away_points"]) - adj / 2, 1)
    if ens.get("home_win_prob_method") != "sim_margin_sd":
        ens["home_win_prob"] = round(calibrate(margin), 4)
    if "_margins" in pred:
        pred["_margins"] = [m + adj for m in pred["_margins"]]
    pred.setdefault("components", {})["qb_injury_residual"] = {
        "model_id": MODEL_ID,
        "home_margin_adjustment": round(adj, 3),
        "features": {k: round(v, 4) for k, v in feats.items()},
        **dict(extra or {}),
    }
    return pred
