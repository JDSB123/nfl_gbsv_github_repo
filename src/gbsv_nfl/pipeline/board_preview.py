"""Flat per-game preview row for predictions/latest.json (``games[].preview``).

Always emitted, even when the staking gate fails (``status="preview"``), so the
dashboard can show model numbers without a published pick. Never changes staking.

Market inputs are the FG cells on the board (sharp book). The cell's
``american_price`` is the home (spread, moneyline) or over (total) side and
``opposite_american_price`` is the same book's away/under price at the same line.
Market probability is a two-way no-vig: p_a / (p_a + p_b) from both break-even
probabilities. If the matching opposite price is unavailable, no-vig probability
and price edge remain unavailable; a single quote does not establish the vig.

Scores, margin, total and model spread share one public projection
(``board_projection.public_projection``): ``home_spread = -(home - away)`` at one
precision.

Spread/total probabilities (2026-11-28): the raw Normal(projection - line, sigma) was
badly overconfident (2023-25 log loss 0.704/0.705, worse than a coin flip). The stats
signal is now the walk-forward Platt calibration (``stats_joint_coefs`` CAL_COVER /
CAL_OVER, b=0), combined with the book's two-way no-vig on the log-odds scale
(``board_pricing.market_anchored_prob``). A no-skill signal therefore yields the market
probability (edge ~0) instead of a phantom edge from the market's own lean, and the
edge always has the sign of projection minus line, so a projection under the line can
never show an Over edge. Raw Normal and stats-only calibrated values are published as
labelled diagnostics. Lines/prices are the board cell's own book.
Since 2026-11-29 both slopes are 0 (docs/decisions/ADR_CALIBRATION_SHRINK.md): the value
probability is the market's, every edge is 0, fire is 1 and there is no lean; the payload
says so (``value_signal_status``) and publishes the live slopes. Published side
probabilities are unconditional and symmetric:
    home_cover = p * (1 - push), away_cover = (1 - p) * (1 - push)
    over = q * (1 - push_t),     under = (1 - q) * (1 - push_t)
Edge probability compares like with like (both conditional on no push):
    edge = model P(side | no push) - market no-vig P(side).

FG moneyline (2026-11-29, docs/decisions/ADR_MODEL_FIXES_ROUND2.md): ``home_win_prob`` is the
stats-only Normal(public margin) win probability; the value probability is
``market_relative_prob(home_win_prob, no-vig, CAL_MONEYLINE_MARKET a)``, which is the no-vig
price at the live slope 0, so the moneyline edge is 0 and ``value_signal_status["moneyline"]``
is ``NO_SIGNAL_BEYOND_MARKET``.

Fire rating (1-5) buckets ``best_edge_prob`` (max over the four spread/total
sides) with ``board_pricing.fire``. ``research_fire_rating`` is that same bucket
before the eligibility gate. Official ``fire_rating`` is forced to 1 when the
pick path would withhold the market. A missing edge leaves research fire absent
(``None``); official ``fire(None)`` stays 1.
"""

from __future__ import annotations

import math
from typing import Any

from gbsv_nfl.models import stats_joint_coefs
from gbsv_nfl.pipeline.board_pricing import (
    FG_CALIBRATION_METHOD,
    FG_ML_CALIBRATION_METHOD,
    FG_SIGMA_MARGIN,
    NO_SIGNAL_BEYOND_MARKET,
    NO_SIGNAL_REASON,
    calibrated_cover_probs,
    fg_moneyline_slope,
    fire,
    has_market_signal,
    market_anchored_prob,
    market_relative_prob,
    research_fire,
)
from gbsv_nfl.pipeline.board_projection import public_projection, publish_public_projection
from gbsv_nfl.pipeline.fire_eligibility import copy_fire_gate_fields, is_fire_eligible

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
    return None, None


def _r(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(x, n)


def _fire_target(best_side: str | None) -> str | None:
    """Pick-card target for the spread or total side that produced the headline edge."""
    if best_side in {"home_cover", "away_cover"}:
        return "home_cover"
    if best_side in {"over", "under"}:
        return "over"
    return None


def build_game_preview(
    game: dict[str, Any], cells: list[dict[str, Any]], prediction: dict[str, Any] | None
) -> dict[str, Any]:
    fg = {c.get("market"): c for c in cells if c.get("segment") == "FG"}
    spread_cell = fg.get("spread") or {}
    total_cell = fg.get("total") or {}
    ml_cell = fg.get("moneyline") or {}
    pred = prediction or {}
    publish_public_projection(pred)
    ens = pred.get("ensemble") or {}
    cmp = pred.get("market_comparison") or {}
    proj = public_projection(ens) or {}
    _diag = ens.get("diagnostics")
    diag_ens: dict[str, Any] = _diag if isinstance(_diag, dict) else {}
    _platt = cmp.get("platt_diagnostics")
    if not isinstance(_platt, dict):
        _platt = cmp.get("calibrated")
    platt: dict[str, Any] = _platt if isinstance(_platt, dict) else {}

    # Price against the exact line shown (the board cell's book), never the schedule line.
    market_home_spread = spread_cell.get("line")
    if market_home_spread is None:
        market_home_spread = cmp.get("home_spread")
    total_line = total_cell.get("line")
    if total_line is None:
        total_line = cmp.get("total")
    margin = proj.get("home_margin")
    total = proj.get("total")
    model_spread = proj.get("home_spread")
    pts = (proj.get("home_points"), proj.get("away_points"))

    spread_edge = (
        round(margin + market_home_spread, 2)
        if margin is not None and market_home_spread is not None
        else None
    )
    total_edge = (
        round(total - total_line, 2) if total is not None and total_line is not None else None
    )

    # Conditional (no-push) probabilities: walk-forward Platt calibration of the points
    # edge (``board_pricing.calibrated_cover_probs``); push mass from N(edge, sigma).
    p_home: float | None = None
    q_over: float | None = None
    raw_home: float | None = None
    raw_over: float | None = None
    push = push_t = 0.0
    if spread_edge is not None:
        p_home, push, raw_home = calibrated_cover_probs(
            spread_edge, stats_joint_coefs.CAL_COVER, market_home_spread
        )
    if total_edge is not None:
        q_over, push_t, raw_over = calibrated_cover_probs(
            total_edge, stats_joint_coefs.CAL_OVER, total_line
        )
    calibrated = p_home is not None or q_over is not None

    mkt_home, spread_method = (
        no_vig(spread_cell.get("american_price"), spread_cell.get("opposite_american_price"))
        if market_home_spread is not None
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

    # Value probability: market no-vig log-odds plus the calibrated stats signal
    # (``board_pricing.market_anchored_prob``). Stats-only calibrated values are kept.
    stats_home, stats_over = p_home, q_over
    if p_home is not None:
        p_home = market_anchored_prob(p_home, mkt_home)
    if q_over is not None:
        q_over = market_anchored_prob(q_over, mkt_over)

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
    # One projection drives every side: the shown side is the one the predicted score
    # points to against the displayed line (spread first, then total); its edge and fire
    # follow from N(projection - line, sigma). Nothing is hidden; a negative edge is fire 1.
    projected = []
    if spread_edge is not None and spread_edge != 0:
        projected.append("home_cover" if spread_edge > 0 else "away_cover")
    if total_edge is not None and total_edge != 0:
        projected.append("over" if total_edge > 0 else "under")
    # Only a positive edge names a best-edge side. A zero edge (calibration slope 0: the value
    # probability is the market's) leaves it to ``board_sides``, which publishes the projection
    # side labelled ``projection_vs_line`` instead of as an edge.
    known: dict[str, float] = {k: v for k in projected if (v := edges.get(k)) is not None and v > 0}
    best_side = max(known, key=known.__getitem__) if known else None
    best = known.get(best_side) if best_side else None
    # Official fire is gated below. Research fire is this same bucket, ungated.
    fire_rating_value = fire(best)
    research_fire_value = research_fire(best)
    # Full-game moneyline uses the same Normal public projection as spread/total.
    # Keep the ensemble Platt estimate as diagnostics only.
    hwp = (
        None
        if margin is None
        else _r(0.5 * (1.0 + math.erf(margin / (FG_SIGMA_MARGIN * math.sqrt(2.0)))))
    )
    methods = {m for m in (spread_method, total_method) if m}

    cover_slope = float(stats_joint_coefs.CAL_COVER["a"])
    over_slope = float(stats_joint_coefs.CAL_OVER["a"])
    spread_signal = has_market_signal(cover_slope)
    total_signal = has_market_signal(over_slope)
    # FG moneyline value probability relative to the price (ADR_MODEL_FIXES_ROUND2): slope 0
    # is the market's no-vig, so the edge is 0. ``home_win_prob`` stays the stats-only Normal.
    ml_slope = fg_moneyline_slope()
    ml_signal = has_market_signal(ml_slope)
    value_home_ml = market_relative_prob(hwp, mkt_home_ml, ml_slope)
    projected_spread = projected[0] if projected and projected[0].endswith("cover") else None
    # A lean vs the market needs a calibrated signal: with a slope of 0 the value probability
    # is the market's, so the projection side is still published (``projected_spread_side``)
    # but never as a lean.
    lean_side = projected_spread if spread_signal else None
    no_signal = [
        m
        for m, ok in (("spread", spread_signal), ("total", total_signal), ("moneyline", ml_signal))
        if not ok
    ]
    preview = {
        "status": "preview",
        "game_id": game.get("game_id"),
        "week": game.get("week"),
        "kickoff_utc": game.get("kickoff_utc"),
        "home_team_id": game.get("home_team_id"),
        "away_team_id": game.get("away_team_id"),
        "model_id": pred.get("model_id"),
        # The stats model's own input-policy certification, published unchanged (None when
        # the prediction does not state it). The pick card serves only an explicit False.
        "market_inputs_used": pred.get("market_inputs_used"),
        "predicted_home_score": pts[0],
        "predicted_away_score": pts[1],
        "predicted_margin": margin,
        "predicted_total": total,
        # Explicit labels (aliases of the coherent projection / market line).
        "model_margin": margin,
        "model_spread": model_spread,
        "model_total": total,
        "lean_vs_market_spread": market_home_spread,
        "lean_vs_market_side": lean_side,
        "home_win_prob": hwp,
        "home_win_prob_method": "normal_public_margin" if hwp is not None else None,
        "platt_home_win_prob_diagnostic": ens.get("home_win_prob"),
        "market_home_spread": market_home_spread,
        "market_home_spread_price": (
            spread_cell.get("american_price") if market_home_spread is not None else None
        ),
        "market_away_spread_price": (
            spread_cell.get("opposite_american_price") if market_home_spread is not None else None
        ),
        "market_total": total_line,
        "market_over_price": total_cell.get("american_price") if total_line is not None else None,
        "market_under_price": (
            total_cell.get("opposite_american_price") if total_line is not None else None
        ),
        "market_home_ml": ml_cell.get("american_price"),
        "market_away_ml": ml_cell.get("opposite_american_price"),
        "market_bookmaker": spread_cell.get("bookmaker") or total_cell.get("bookmaker"),
        "market_spread_bookmaker": spread_cell.get("bookmaker"),
        "market_total_bookmaker": total_cell.get("bookmaker"),
        "market_ml_bookmaker": ml_cell.get("bookmaker"),
        "market_spread_quote_asof_utc": spread_cell.get("quote_timestamp_utc"),
        "market_total_quote_asof_utc": total_cell.get("quote_timestamp_utc"),
        "market_ml_quote_asof_utc": ml_cell.get("quote_timestamp_utc"),
        "market_devig_method": "two_way" if methods == {"two_way"} else None,
        "home_cover_prob": _r(None if p_home is None else p_home * (1 - push)),
        "away_cover_prob": _r(None if p_home is None else (1 - p_home) * (1 - push)),
        "push_prob": _r(push),
        "over_prob": _r(None if q_over is None else q_over * (1 - push_t)),
        "under_prob": _r(None if q_over is None else (1 - q_over) * (1 - push_t)),
        "total_push_prob": _r(push_t),
        "probs_calibrated": calibrated,
        "calibration_method": FG_CALIBRATION_METHOD if calibrated else None,
        # Live slopes of the calibrated signal; 0 means the value probability is the market's.
        "spread_calibration_slope": cover_slope,
        "total_calibration_slope": over_slope,
        "moneyline_calibration_slope": ml_slope,
        "moneyline_calibration_method": FG_ML_CALIBRATION_METHOD,
        "value_signal_status": {
            "spread": "CALIBRATED" if spread_signal else NO_SIGNAL_BEYOND_MARKET,
            "total": "CALIBRATED" if total_signal else NO_SIGNAL_BEYOND_MARKET,
            "moneyline": "CALIBRATED" if ml_signal else NO_SIGNAL_BEYOND_MARKET,
        },
        "value_signal_unavailable_reason": NO_SIGNAL_REASON if no_signal else None,
        # Calibrated stats-only P(side | no push) before combining with the market.
        "stats_calibrated_home_cover_prob": _r(stats_home),
        "stats_calibrated_over_prob": _r(stats_over),
        "probability_combination": (
            "market_logit_plus_calibrated_stats_signal" if calibrated else None
        ),
        # Uncalibrated Normal(projection - line, sigma), P(side | no push): diagnostic only.
        "raw_normal_home_cover_prob_diagnostic": _r(raw_home),
        "raw_normal_over_prob_diagnostic": _r(raw_over),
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
        # Value probability (``board_pricing.market_relative_prob``); == market at slope 0.
        "value_home_win_prob": _r(value_home_ml),
        "value_away_win_prob": _r(None if value_home_ml is None else 1 - value_home_ml),
        "home_ml_edge_prob": _r(edge(value_home_ml, mkt_home_ml)),
        "best_edge_side": best_side,
        "best_edge_prob": _r(best),
        "fire_rating": fire_rating_value,
        "research_fire_rating": research_fire_value,
        "pick_rule": "side_from_projected_score_vs_displayed_line",
        "projected_spread_side": projected_spread,
        "staking_policy": pred.get("staking_policy", "PASS"),
        "probability_source": FG_CALIBRATION_METHOD if calibrated else None,
        "diagnostics": {
            "monte_carlo_home_points": diag_ens.get("monte_carlo_home_points"),
            "monte_carlo_away_points": diag_ens.get("monte_carlo_away_points"),
            "analytic_home_margin": diag_ens.get("analytic_home_margin"),
            "analytic_total": diag_ens.get("analytic_total"),
            "platt_home_cover_prob": platt.get("home_cover_prob"),
            "platt_over_prob": platt.get("over_prob"),
            "platt_method": platt.get("method"),
        },
    }
    copy_fire_gate_fields(pred, preview)
    # Gate the market that produced best_edge_prob (spread vs total), using the
    # same overlay status the pick path would assign to that target.
    target = _fire_target(best_side)
    if target is not None and not is_fire_eligible(preview, segment="FG", target=target):
        preview["fire_rating"] = 1
    return preview
