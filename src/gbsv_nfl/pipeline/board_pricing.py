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
