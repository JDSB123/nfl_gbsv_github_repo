"""QB-form and value-weighted-absence margin residual on top of stats_ensemble_v5_joint.

Stats only; market lines are never inputs. All inputs are strictly prior to the target
week. Features (home minus away):

* ``qcp`` / ``qepa``: the projected starter's recency-weighted CPOE and EPA/dropback over
  his own games with >= 10 dropbacks (EWM, half-life 8 games, across teams).
* ``qlow``: starter has < 200 known prior dropbacks (low-sample flag).
* ``tcp``: team passing CPOE, EWM half-life 6 team games.
* ``ol``..``db``: sum over Out/Doubtful non-QB players of their trailing 6-appearance
  average snap share, by position group.

Coefficients are fit by ``scripts/research/stats_improvement_20261021/live_residual_backtest.py``
using this module's feature code; see docs/audits/STATS_IMPROVEMENT_2026-10-21.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from gbsv_nfl.models.qb_identity import QbIdentityIndex
from gbsv_nfl.providers.nflverse_snap_counts import player_key

QB_HALFLIFE_GAMES = 8.0
TEAM_HALFLIFE_GAMES = 6.0
MIN_GAME_DROPBACKS = 10
LOW_SAMPLE_DROPBACKS = 200
SNAP_APPEARANCES = 6
ABSENT_STATUSES = frozenset({"Out", "Doubtful"})
GROUPS = ("ol", "rec", "rb", "dl", "lb", "db")
FEATURES = ("qcp", "qepa", "qlow", "tcp", *GROUPS)
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
_GROUP_OF = {
    **dict.fromkeys(("T", "G", "C", "OL", "OT", "OG"), "ol"),
    **dict.fromkeys(("WR", "TE"), "rec"),
    **dict.fromkeys(("RB", "FB"), "rb"),
    **dict.fromkeys(("DE", "DT", "NT", "DL"), "dl"),
    **dict.fromkeys(("LB", "OLB", "ILB", "MLB"), "lb"),
    **dict.fromkeys(("CB", "S", "SS", "FS", "DB"), "db"),
}

# Live-code fit on 2017-2025 rows (alpha tuned on 2019-2022 folds). Walk-forward check:
# 2026 wk1-6 margin MAE 9.684 -> 9.531, winner 57.0% -> 63.4%; 2023-25 10.213 -> 10.182.
COEFS: dict[str, Any] | None = {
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


def features(
    home: tuple[Any, Any, float],
    away: tuple[Any, Any, float],
    home_tcp: float | None,
    away_tcp: float | None,
    home_abs: Mapping[str, float],
    away_abs: Mapping[str, float],
    fill: Mapping[str, float],
) -> dict[str, float]:
    """Home-minus-away feature vector; missing QB/team values use the fitted medians."""

    def f(v: Any, k: str) -> float:
        return float(fill[k]) if v is None else float(v)

    return {
        "qcp": f(home[0], "qcp_side") - f(away[0], "qcp_side"),
        "qepa": f(home[1], "qepa_side") - f(away[1], "qepa_side"),
        "qlow": float(home[2] < LOW_SAMPLE_DROPBACKS) - float(away[2] < LOW_SAMPLE_DROPBACKS),
        "tcp": f(home_tcp, "tcp_side") - f(away_tcp, "tcp_side"),
        **{g: float(home_abs.get(g, 0.0)) - float(away_abs.get(g, 0.0)) for g in GROUPS},
    }


def margin_adjustment(feats: Mapping[str, float], coefs: Mapping[str, Any] | None = None) -> float:
    """Ridge residual (standardized, no intercept) added to the joint home margin."""
    c = COEFS if coefs is None else coefs
    if not c:
        return 0.0
    return float(sum(c["beta"][k] * (feats[k] - c["mu"][k]) / c["sd"][k] for k in FEATURES))


def apply_to_prediction(
    pred: dict[str, Any], adj: float, feats: Mapping[str, float], calibrate: Any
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
        "model_id": "qb_cpoe_injury_residual_v1",
        "home_margin_adjustment": round(adj, 3),
        "features": {k: round(v, 4) for k, v in feats.items()},
    }
    return pred
