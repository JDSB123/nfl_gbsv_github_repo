"""Red-zone TD-rate total residual on top of stats_ensemble_v5_joint (totals only).

Stats only; market lines are never inputs. For each team, the per-game red-zone TD rate
(``UnitGameEfficiency.rz_td``: share of drives reaching the opponent 20 that end in an
offensive TD) is pooled over its last ``WINDOW_GAMES`` games strictly before the target
week (across seasons), weighted by red-zone drives, and shrunk to the league rate with
``SHRINK_DRIVES`` pseudo-drives:

    off(T) = (RZ TDs + K * league) / (RZ drives + K) - league    (T on offense)
    dfn(T) = same over games where T was the defense            (rate allowed)
    rz_s   = off(home) + dfn(away) + off(away) + dfn(home)

The total shift is ``beta * (rz_s - mu) / sd`` (ridge, no intercept). Margins are
unchanged. Fit and backtest: ``scripts/research/feature_test_20261022/``; results in
docs/audits/FEATURE_TEST_2026-10-22.md.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

WINDOW_GAMES = 16
SHRINK_DRIVES = 20.0
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}

# Live-code fit on 2017-2025 rows (alpha tuned on 2019-2022 folds) by
# scripts/research/feature_test_20261022/exp_live.py. Walk-forward total MAE:
# 2026 wk1-6 11.504 -> 11.425; 2023-25 10.364 -> 10.350 (margins unchanged).
COEFS: dict[str, Any] | None = {
    "alpha": 1,
    "fit_rows": "2017-2025",
    "league": 0.5440591245025582,
    "mu": 0.032568625928436394,
    "sd": 0.12369888199340186,
    "beta": 0.4335970138695493,
}


def _t(team: str | None) -> str:
    t = (team or "").upper()
    return _ALIASES.get(t, t)


Pool = tuple[float, float]  # (RZ TDs, RZ drives) over the window


def team_rates(
    units: Iterable[Any], season: int, week: int
) -> tuple[dict[str, Pool], dict[str, Pool]]:
    """Per team: pooled RZ TDs/drives over its last games before ``(season, week)``."""
    off: dict[str, list[tuple[tuple[int, int], float, float]]] = {}
    dfn: dict[str, list[tuple[tuple[int, int], float, float]]] = {}
    cut = (season, week)
    for u in units:
        key = (int(u.season), int(u.week))
        rate = getattr(u, "rz_td", None)
        drives = float(getattr(u, "rz_drives", 0) or 0)
        if key >= cut:
            continue
        row = (key, (rate or 0.0) * drives, drives)
        off.setdefault(_t(u.offense), []).append(row)
        dfn.setdefault(_t(u.defense), []).append(row)

    def pool(d: dict[str, list[tuple[tuple[int, int], float, float]]]) -> dict[str, Pool]:
        out: dict[str, Pool] = {}
        for k, v in d.items():
            last = sorted(v)[-WINDOW_GAMES:]
            out[k] = (sum(r[1] for r in last), sum(r[2] for r in last))
        return out

    return pool(off), pool(dfn)


def shrunk(p: Pool | None, league: float) -> float:
    tds, drives = p or (0.0, 0.0)
    return (tds + SHRINK_DRIVES * league) / (drives + SHRINK_DRIVES) - league


def has_drive_counts(units: Iterable[Any]) -> bool:
    """False for pre-v4 cached aggregates (no rz_drives): the feature would be all-zero."""
    return any(int(getattr(u, "rz_drives", 0) or 0) > 0 for u in units)


def feature(
    off: dict[str, Pool], dfn: dict[str, Pool], home: str, away: str, league: float
) -> float:
    h, a = _t(home), _t(away)
    return (
        shrunk(off.get(h), league)
        + shrunk(dfn.get(a), league)
        + shrunk(off.get(a), league)
        + shrunk(dfn.get(h), league)
    )


def total_adjustment(rz_s: float, coefs: dict[str, Any] | None = None) -> float:
    c = COEFS if coefs is None else coefs
    if not c:
        return 0.0
    return float(c["beta"] * (rz_s - c["mu"]) / c["sd"])


def apply_to_prediction(pred: dict[str, Any], adj: float, rz_s: float) -> dict[str, Any]:
    """Shift the FG total by ``adj`` (split evenly between teams); the margin is unchanged."""
    ens = pred.get("ensemble") or {}
    if ens.get("total") is None:
        return pred
    ens["total"] = round(float(ens["total"]) + adj, 2)
    if ens.get("home_points") is not None and ens.get("away_points") is not None:
        ens["home_points"] = round(float(ens["home_points"]) + adj / 2, 1)
        ens["away_points"] = round(float(ens["away_points"]) + adj / 2, 1)
    if "_totals" in pred:
        pred["_totals"] = [t + adj for t in pred["_totals"]]
    pred.setdefault("components", {})["rz_total_residual"] = {
        "model_id": "rz_td_total_residual_v1",
        "total_adjustment": round(adj, 3),
        "rz_s": round(rz_s, 4),
    }
    return pred
