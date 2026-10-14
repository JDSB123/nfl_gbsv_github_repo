"""Flat per-game preview row for predictions/latest.json (``games[].preview``).

Always emitted, even when the staking gate fails (``status="preview"``), so the
dashboard can show model numbers without a published pick. Never changes staking.

Market inputs are the FG cells on the board (sharp book). The cell's
``american_price`` is the home (spread, moneyline) or over (total) side and
``opposite_american_price`` is the same book's away/under price at the same line.
Market probability is a two-way no-vig: p_a / (p_a + p_b) from both break-even
probabilities. Only when the opposite price is missing does it fall back to the
one-sided approximation (break-even minus half of ASSUMED_OVERROUND).

Model probabilities use the Platt-calibrated P(side | no push) (intercept-free,
see ``stats_joint_coefs``) and fall back to raw simulation. Published side
probabilities are unconditional and symmetric:
    home_cover = p * (1 - push), away_cover = (1 - p) * (1 - push)
    over = q * (1 - push_t),     under = (1 - q) * (1 - push_t)
Edge probability compares like with like (both conditional on no push):
    edge = model P(side | no push) - market no-vig P(side).

Fire rating (1-5) buckets ``best_edge_prob`` (max over the four spread/total
sides). Thresholds are the 2023-25 historical quantiles of the best calibrated
edge per game (855 games, model vs closing line, market taken as 50/50 because
historical prices are not stored):
    5: >= 0.037 (top ~5%)    4: >= 0.025 (top ~15%)
    3: >= 0.016 (top ~35%)   2: >= 0.009 (top ~60%)   1: otherwise / no market
"""

from __future__ import annotations

import math
from typing import Any

from gbsv_nfl.models import stats_joint_coefs

ASSUMED_OVERROUND = 0.025
FIRE_THRESHOLDS: tuple[tuple[float, int], ...] = ((0.037, 5), (0.025, 4), (0.016, 3), (0.009, 2))


def fire_rating(edge_prob: float | None) -> int:
    if edge_prob is None:
        return 1
    for cut, rating in FIRE_THRESHOLDS:
        if edge_prob >= cut:
            return rating
    return 1


def _breakeven(american: Any) -> float | None:
    if not isinstance(american, (int, float)) or isinstance(american, bool) or american == 0:
        return None
    a = float(american)
    return 100.0 / (a + 100.0) if a > 0 else -a / (-a + 100.0)


def no_vig(price: Any, opposite: Any) -> tuple[float | None, str | None]:
    """Market probability of the quoted side and the method used."""
    pa, pb = _breakeven(price), _breakeven(opposite)
    if pa is not None and pb is not None and pa + pb > 0:
        return pa / (pa + pb), "two_way"
    if pa is not None:
        return min(max(pa - ASSUMED_OVERROUND / 2, 0.0), 1.0), "one_sided_approx"
    return None, None


def _platt(edge: float, c: dict[str, float]) -> float:
    return 1 / (1 + math.exp(-(c["a"] * edge / c["sd"] + c["b"])))


def _r(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(x, n)


def build_game_preview(
    game: dict[str, Any], cells: list[dict[str, Any]], prediction: dict[str, Any] | None
) -> dict[str, Any]:
    fg = {c.get("market"): c for c in cells if c.get("segment") == "FG"}
    spread_cell = fg.get("spread") or {}
    total_cell = fg.get("total") or {}
    ml_cell = fg.get("moneyline") or {}
    pred = prediction or {}
    ens = pred.get("ensemble") or {}
    cmp = pred.get("market_comparison") or {}
    has_joint = (pred.get("components") or {}).get("joint") is not None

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

    push = float(cmp.get("push_prob") or 0.0)
    push_t = 0.0
    if cmp.get("over_prob") is not None and cmp.get("under_prob") is not None:
        push_t = max(0.0, 1.0 - cmp["over_prob"] - cmp["under_prob"])

    # Conditional (no-push) model probabilities.
    p_home: float | None = None
    q_over: float | None = None
    calibrated = False
    if has_joint and spread_edge is not None:
        p_home, calibrated = _platt(spread_edge, stats_joint_coefs.CAL_COVER), True
    elif cmp.get("home_cover_prob") is not None and push < 1:
        p_home = cmp["home_cover_prob"] / (1 - push)
    if has_joint and total_edge is not None:
        q_over, calibrated = _platt(total_edge, stats_joint_coefs.CAL_OVER), True
    elif cmp.get("over_prob") is not None and push_t < 1:
        q_over = cmp["over_prob"] / (1 - push_t)

    mkt_home, spread_method = (
        no_vig(spread_cell.get("american_price"), spread_cell.get("opposite_american_price"))
        if home_spread is not None
        else (None, None)
    )
    mkt_over, total_method = (
        no_vig(total_cell.get("american_price"), total_cell.get("opposite_american_price"))
        if total_line is not None
        else (None, None)
    )
    mkt_home_ml, ml_method = no_vig(
        ml_cell.get("american_price"), ml_cell.get("opposite_american_price")
    )

    def edge(p: float | None, m: float | None) -> float | None:
        return None if p is None or m is None else p - m

    edges = {
        "home_cover": edge(p_home, mkt_home),
        "away_cover": edge(
            None if p_home is None else 1 - p_home, None if mkt_home is None else 1 - mkt_home
        ),
        "over": edge(q_over, mkt_over),
        "under": edge(
            None if q_over is None else 1 - q_over, None if mkt_over is None else 1 - mkt_over
        ),
    }
    known = {k: v for k, v in edges.items() if v is not None}
    best_side = max(known, key=known.__getitem__) if known else None
    best = known.get(best_side) if best_side else None
    hwp = ens.get("home_win_prob")
    methods = {m for m in (spread_method, total_method) if m}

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
        "market_home_spread_price": (
            spread_cell.get("american_price") if home_spread is not None else None
        ),
        "market_away_spread_price": (
            spread_cell.get("opposite_american_price") if home_spread is not None else None
        ),
        "market_total": total_line,
        "market_over_price": total_cell.get("american_price") if total_line is not None else None,
        "market_under_price": (
            total_cell.get("opposite_american_price") if total_line is not None else None
        ),
        "market_home_ml": ml_cell.get("american_price"),
        "market_away_ml": ml_cell.get("opposite_american_price"),
        "market_bookmaker": spread_cell.get("bookmaker") or total_cell.get("bookmaker"),
        "market_devig_method": (
            "two_way" if methods == {"two_way"} else ("one_sided_approx" if methods else None)
        ),
        "home_cover_prob": _r(None if p_home is None else p_home * (1 - push)),
        "away_cover_prob": _r(None if p_home is None else (1 - p_home) * (1 - push)),
        "push_prob": _r(push),
        "over_prob": _r(None if q_over is None else q_over * (1 - push_t)),
        "under_prob": _r(None if q_over is None else (1 - q_over) * (1 - push_t)),
        "total_push_prob": _r(push_t),
        "probs_calibrated": calibrated,
        "calibration_method": "platt_2018_2022_walk_forward_b0" if calibrated else None,
        "spread_edge_pts": spread_edge,
        "total_edge_pts": total_edge,
        "market_home_cover_prob": _r(mkt_home),
        "market_over_prob": _r(mkt_over),
        "market_home_ml_prob": _r(mkt_home_ml),
        "market_ml_devig_method": ml_method,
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
