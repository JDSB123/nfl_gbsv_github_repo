"""Projection-consistent pricing for the board preview (display/pick layer only).

Every preview probability is derived from the projection itself:

    P(side) = normal(projection - line, sigma)        (spread, total, team total)
    P(home wins segment) = normal(segment margin, sigma_margin)

so a projection under the line can never produce an Over-side probability above 0.5.
Edges are priced against the exact line and book shown on the row (two-way no-vig of
that book's own prices). A pick is shown only when the probability-edge sign equals the
point-edge sign (``sign_consistent``); fire is one monotone function of that edge.

Sigmas: FG margin/total use the residual SDs that came with the 2018-2022 walk-forward
calibration (``stats_joint_coefs`` CAL_COVER/CAL_OVER ``sd``; read only, never modified).
1H/1Q and team totals use the segment residual SDs/correlation in
``board_preview_segments.SEGMENT_PARAMS``. No retrain and no model-fingerprint change.
"""

from __future__ import annotations

import math

from gbsv_nfl.models import stats_joint_coefs

FG_SIGMA_MARGIN = float(stats_joint_coefs.CAL_COVER["sd"])
FG_SIGMA_TOTAL = float(stats_joint_coefs.CAL_OVER["sd"])
# One monotone edge -> fire map for every market (edge = model P - market no-vig P).
FIRE_CUTS: tuple[tuple[float, int], ...] = ((0.08, 5), (0.06, 4), (0.04, 3), (0.02, 2))


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def cover_probs(edge_pts: float, sigma: float, line: float | None) -> tuple[float, float]:
    """(P(side A | no push), P(push)) for X ~ N(edge_pts, sigma) against 0.

    ``edge_pts`` = projection - line (spread: margin + home line). Whole-number lines
    carry a push mass of P(|X| < 0.5).
    """
    s = max(float(sigma), 1e-6)
    whole = line is not None and abs(float(line) - round(float(line))) < 1e-9
    if whole:
        push = phi((0.5 - edge_pts) / s) - phi((-0.5 - edge_pts) / s)
        win = 1.0 - phi((0.5 - edge_pts) / s)
        return (win / (1.0 - push) if push < 1 else 0.5), push
    return 1.0 - phi(-edge_pts / s), 0.0


# Walk-forward Platt calibration (``stats_joint_coefs`` CAL_COVER / CAL_OVER, fit 2018-2022
# OOF, slope-only, b=0). The raw Normal(projection - line, sigma) is badly overconfident:
# on 2023-25 its log loss is 0.704/0.705 (worse than a coin flip, ln 2 = 0.6931) while the
# calibrated map scores 0.6944 (cover) / 0.6931 (over). Published side probabilities, edges
# and fire therefore use the calibrated value; the raw Normal is kept as a labelled
# diagnostic. b=0 keeps the map odd-symmetric: P > 0.5 exactly when the projection is on
# that side of the line, so the side shown never flips.
#
# 2026-11-29 (docs/decisions/ADR_CALIBRATION_SHRINK.md): both slopes were shrunk to 0 by a
# pre-registered rule (their walk-forward OOF 95% intervals include 0). The calibrated signal
# is then 0.5 at every edge, so the value probability is exactly the market's no-vig, the edge
# is 0 and fire is 1. The label says which calibration is live; the slopes are published too.
# Rollback: "platt_walk_forward_2018_2022" with CAL_COVER a=0.31386, CAL_OVER a=0.03268.
FG_CALIBRATION_METHOD = stats_joint_coefs.CAL_METHOD
# Published for a market whose live calibration slope is 0: the model adds nothing to the price.
NO_SIGNAL_BEYOND_MARKET = stats_joint_coefs.NO_SIGNAL_STATUS
NO_SIGNAL_REASON = (
    "calibration slope shrunk to 0 (walk-forward 95% interval includes 0): the stats model "
    "adds no information beyond the market price; no edge, no lean"
)


def has_market_signal(slope: float | None) -> bool:
    """True when a calibration slope lets the stats projection move a price off the market."""
    return slope is not None and slope > 0


def platt_side_prob(edge_pts: float, cal: dict[str, float]) -> float:
    """Calibrated P(side A | no push) for a points edge (projection - line)."""
    z = cal["a"] * edge_pts / cal["sd"] + cal.get("b", 0.0)
    return 1.0 / (1.0 + math.exp(-z))


def calibrated_cover_probs(
    edge_pts: float, cal: dict[str, float], line: float | None
) -> tuple[float, float, float]:
    """(calibrated P(side A | no push), P(push), raw Normal P(side A | no push)).

    Push mass is a property of the score distribution, so it stays from the Normal with
    the residual SD; only the side probability is recalibrated.
    """
    raw, push = cover_probs(edge_pts, cal["sd"], line)
    return platt_side_prob(edge_pts, cal), push, raw


def market_anchored_prob(p_stats: float, market_prob: float | None) -> float:
    """Combine the calibrated stats signal with the book's two-way no-vig probability.

    ``logit(p_stats)`` is the calibrated evidence the projection adds relative to a fair
    market at the displayed line (b=0, so it is 0 when projection == line). Adding it to
    the market's log-odds gives the probability used for value:

        P = sigmoid(logit(market) + logit(p_stats))

    * a no-skill model (slope ~0) returns the market probability: edge ~0, never a
      phantom edge from the market's own lean;
    * the edge ``P - market`` always has the sign of the projection minus the line;
    * at an even market (0.5) this is exactly the walk-forward calibrated ``p_stats``.
    Without a two-way market price it falls back to ``p_stats``.
    """
    if market_prob is None:
        return p_stats
    if p_stats == 0.5:
        return market_prob  # no signal (slope 0): exactly the market, no float residue
    m = min(max(market_prob, 1e-6), 1 - 1e-6)
    q = min(max(p_stats, 1e-6), 1 - 1e-6)
    z = math.log(m / (1 - m)) + math.log(q / (1 - q))
    return 1.0 / (1.0 + math.exp(-z))


FG_ML_CALIBRATION_METHOD = stats_joint_coefs.CAL_MONEYLINE_METHOD


def fg_moneyline_slope() -> float:
    """Live FG moneyline market-relative slope (``stats_joint_coefs.CAL_MONEYLINE_MARKET``)."""
    return float(stats_joint_coefs.CAL_MONEYLINE_MARKET["a"])


def market_relative_prob(
    p_model: float | None, market_prob: float | None, slope: float
) -> float | None:
    """Value probability for a market whose model probability is already on the outcome scale
    (FG moneyline): ``sigmoid(logit(m) + slope * (logit(p_model) - logit(m)))``.

    ``slope`` 0 returns the market probability exactly (no information beyond the price); 1
    returns ``p_model`` (the pre-2026-11-29 FG moneyline value). None without a market price
    or a model probability: no value probability, no edge.
    """
    if p_model is None or market_prob is None:
        return None
    if slope == 0:
        return market_prob
    m = min(max(market_prob, 1e-6), 1 - 1e-6)
    q = min(max(p_model, 1e-6), 1 - 1e-6)
    lm = math.log(m / (1 - m))
    z = lm + slope * (math.log(q / (1 - q)) - lm)
    return 1.0 / (1.0 + math.exp(-z))


def fire(edge_prob: float | None, consistent: bool = True) -> int:
    """Monotone in the edge; 1 when there is no edge or the signs disagree."""
    if edge_prob is None or not consistent or edge_prob <= 0:
        return 1
    for cut, rating in FIRE_CUTS:
        if edge_prob >= cut:
            return rating
    return 1


def research_fire(edge_prob: float | None) -> int | None:
    """Same buckets as ``fire`` for a raw edge. ``None`` when there is no edge.

    Official ``fire(None)`` is 1. Research fire stays absent so an unquoted or
    nulled edge is not shown as a rating. 1H/1Q callers that still publish a
    rating keep that published 1; this helper does not apply the skill gate.
    """
    if edge_prob is None:
        return None
    return fire(edge_prob)


def sign_consistent(side_is_a: bool, edge_prob: float | None, edge_pts: float | None) -> bool:
    """Side A (home/over) needs edge_pts > 0; side B (away/under) needs edge_pts < 0."""
    if edge_prob is None or edge_pts is None or edge_prob <= 0:
        return False
    return edge_pts > 0 if side_is_a else edge_pts < 0
