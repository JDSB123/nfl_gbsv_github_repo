"""Probabilities for integer-valued score outcomes under a fitted normal distribution.

Used to price spread and total cells from a regression on the *continuous* outcome
(home margin or total points). NFL margins and totals are integers, so a continuity
correction is applied and pushes are removed explicitly rather than ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

MIN_SIGMA = 1e-6


@dataclass(frozen=True, slots=True)
class OutcomeProbability:
    p_primary: float
    """P(home covers) for spreads or P(over) for totals, conditional on no push."""

    p_push: float
    method: str = "normal_residual_continuity"


def _validate(mu: float, sigma: float) -> None:
    if not math.isfinite(mu):
        raise ValueError("mu must be finite")
    if not math.isfinite(sigma) or sigma <= MIN_SIGMA:
        raise ValueError(f"sigma must be finite and > {MIN_SIGMA}")


def _is_integer(value: float) -> bool:
    return abs(value - round(value)) <= 1e-9


def cover_probability(mu: float, sigma: float, home_handicap: float) -> OutcomeProbability:
    """P(home margin + home_handicap > 0) with margin ~ round(N(mu, sigma)).

    ``home_handicap`` follows the sportsbook convention (negative when home is favoured).
    """
    _validate(mu, sigma)
    dist = NormalDist(mu, sigma)
    threshold = -home_handicap  # home covers when margin > threshold
    if _is_integer(threshold):
        k = round(threshold)
        p_push = dist.cdf(k + 0.5) - dist.cdf(k - 0.5)
        p_cover = 1.0 - dist.cdf(k + 0.5)
    else:
        p_push = 0.0
        p_cover = 1.0 - dist.cdf(math.ceil(threshold) - 0.5)
    return _conditional(p_cover, p_push)


def over_probability(mu: float, sigma: float, total_line: float) -> OutcomeProbability:
    """P(total points > total_line) with total ~ round(N(mu, sigma))."""
    _validate(mu, sigma)
    dist = NormalDist(mu, sigma)
    if _is_integer(total_line):
        k = round(total_line)
        p_push = dist.cdf(k + 0.5) - dist.cdf(k - 0.5)
        p_over = 1.0 - dist.cdf(k + 0.5)
    else:
        p_push = 0.0
        p_over = 1.0 - dist.cdf(math.ceil(total_line) - 0.5)
    return _conditional(p_over, p_push)


def _conditional(p_event: float, p_push: float) -> OutcomeProbability:
    remaining = 1.0 - p_push
    if remaining <= 0.0:
        raise ValueError("push probability leaves no non-push mass")
    p_conditional = min(max(p_event / remaining, 0.0), 1.0)
    return OutcomeProbability(p_primary=p_conditional, p_push=p_push)
