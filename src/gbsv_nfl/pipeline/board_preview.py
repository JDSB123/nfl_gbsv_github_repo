"""Flat per-game preview row for predictions/latest.json (``games[].preview``).

Always emitted, even when the staking gate fails (``status="preview"``), so the
dashboard can show model numbers without a published pick. Never changes staking.

Market inputs are the FG cells on the board (sharp book; spread line and
moneyline price are home side, total price is the over side). Only one side's
price is on the board, so market probability is approximately de-vigged: the
quoted price's break-even probability minus half an assumed sharp overround
(ASSUMED_OVERROUND = 2.5%); the other side is its complement.
Model probabilities prefer the Platt-calibrated values from
``prediction.market_comparison.calibrated`` and fall back to raw simulation.

Fire rating (1-5) buckets ``best_edge_prob`` = max over home/away cover and
over/under of (model prob - market prob):
    5: >= 0.060   4: >= 0.040   3: >= 0.025   2: >= 0.010   1: otherwise / no market
"""

from __future__ import annotations

import math
from typing import Any

from gbsv_nfl.models import stats_joint_coefs

ASSUMED_OVERROUND = 0.025
FIRE_THRESHOLDS: tuple[tuple[float, int], ...] = ((0.06, 5), (0.04, 4), (0.025, 3), (0.01, 2))


def fire_rating(edge_prob: float | None) -> int:
    if edge_prob is None:
        return 1
    for cut, rating in FIRE_THRESHOLDS:
        if edge_prob >= cut:
            return rating
    return 1


def _implied(american: Any) -> float | None:
    if not isinstance(american, (int, float)) or american == 0:
        return None
    a = float(american)
    p = 100.0 / (a + 100.0) if a > 0 else -a / (-a + 100.0)
    return min(max(p - ASSUMED_OVERROUND / 2, 0.0), 1.0)


def _platt(edge: float, c: dict[str, float]) -> float:
    return 1 / (1 + math.exp(-(c["a"] * edge / c["sd"] + c["b"])))


def _r(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(x, n)


def build_game_preview(
    game: dict[str, Any], cells: list[dict[str, Any]], prediction: dict[str, Any] | None
) -> dict[str, Any]:
    fg = {c.get("market"): c for c in cells if c.get("segment") == "FG"}
    spread_cell, total_cell, ml_cell = (
        fg.get("spread") or {},
        fg.get("total") or {},
        fg.get("moneyline") or {},
    )
    pred = prediction or {}
    ens = pred.get("ensemble") or {}
    cmp = pred.get("market_comparison") or {}
    cal = cmp.get("calibrated") or {}

    home_spread = cmp.get("home_spread")
    if home_spread is None:
        home_spread = spread_cell.get("line")
    total_line = cmp.get("total")
    if total_line is None:
        total_line = total_cell.get("line")
    margin, total = ens.get("home_margin"), ens.get("total")

    spread_edge = cmp.get("spread_edge_pts")
    if spread_edge is None and margin is not None and home_spread is not None:
        spread_edge = round(margin + home_spread, 2)
    total_edge = cmp.get("total_edge_pts")
    if total_edge is None and total is not None and total_line is not None:
        total_edge = round(total - total_line, 2)

    has_joint = (pred.get("components") or {}).get("joint") is not None
    home_cover = cal.get("home_cover_prob")
    if home_cover is None and has_joint and spread_edge is not None:
        home_cover = _platt(spread_edge, stats_joint_coefs.CAL_COVER)
    over = cal.get("over_prob")
    if over is None and has_joint and total_edge is not None:
        over = _platt(total_edge, stats_joint_coefs.CAL_OVER)
    calibrated = home_cover is not None or over is not None
    push = cmp.get("push_prob") or 0.0
    if home_cover is None and cmp.get("home_cover_prob") is not None:
        home_cover = cmp["home_cover_prob"]
    away_cover = None if home_cover is None else 1 - home_cover - (0.0 if calibrated else push)
    if over is None and cmp.get("over_prob") is not None:
        over = cmp["over_prob"]
    under = None if over is None else 1 - over

    mkt_home = _implied(spread_cell.get("american_price")) if home_spread is not None else None
    mkt_over = _implied(total_cell.get("american_price")) if total_line is not None else None
    mkt_home_ml = _implied(ml_cell.get("american_price"))

    def edge(p: float | None, m: float | None) -> float | None:
        return None if p is None or m is None else p - m

    edges = {
        "home_cover": edge(home_cover, mkt_home),
        "away_cover": edge(away_cover, None if mkt_home is None else 1 - mkt_home),
        "over": edge(over, mkt_over),
        "under": edge(under, None if mkt_over is None else 1 - mkt_over),
    }
    known = {k: v for k, v in edges.items() if v is not None}
    best_side = max(known, key=known.__getitem__) if known else None
    best = known.get(best_side) if best_side else None
    hwp = ens.get("home_win_prob")

    return {
        "status": "preview",
        "game_id": game.get("game_id"),
        "week": game.get("week"),
        "kickoff_utc": game.get("kickoff_utc"),
        "home_team_id": game.get("home_team_id"),
        "away_team_id": game.get("away_team_id"),
        "model_id": pred.get("model_id"),
        "predicted_home_score": ens.get("home_points"),
        "predicted_away_score": ens.get("away_points"),
        "predicted_margin": margin,
        "predicted_total": total,
        "home_win_prob": hwp,
        "market_home_spread": home_spread,
        "market_home_spread_price": spread_cell.get("american_price")
        if home_spread is not None
        else None,
        "market_total": total_line,
        "market_over_price": total_cell.get("american_price") if total_line is not None else None,
        "market_home_ml": ml_cell.get("american_price"),
        "market_bookmaker": spread_cell.get("bookmaker") or total_cell.get("bookmaker"),
        "home_cover_prob": _r(home_cover),
        "away_cover_prob": _r(away_cover),
        "over_prob": _r(over),
        "under_prob": _r(under),
        "probs_calibrated": calibrated,
        "calibration_method": cal.get("method") if calibrated else None,
        "spread_edge_pts": spread_edge,
        "total_edge_pts": total_edge,
        "market_home_cover_prob": _r(mkt_home),
        "market_over_prob": _r(mkt_over),
        "market_home_ml_prob": _r(mkt_home_ml),
        "home_cover_edge_prob": _r(edges["home_cover"]),
        "away_cover_edge_prob": _r(edges["away_cover"]),
        "over_edge_prob": _r(edges["over"]),
        "under_edge_prob": _r(edges["under"]),
        "home_ml_edge_prob": _r(edge(hwp, mkt_home_ml)),
        "best_edge_side": best_side,
        "best_edge_prob": _r(best),
        "fire_rating": fire_rating(best),
        "staking_policy": pred.get("staking_policy", "PASS"),
    }
