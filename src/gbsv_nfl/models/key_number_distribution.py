"""NFL margin distribution with key number mass at 3 and 7.

Historical NFL margin frequencies show excess mass at key numbers 3 and 7
compared to a pure normal distribution. This module implements a hybrid
distribution that combines a base normal with empirical key-number adjustments.
"""

from __future__ import annotations

import math
from typing import cast

import scipy.stats as stats  # type: ignore[import-untyped]

# Key number probabilities from historical NFL data (2015-2025)
# Symmetric: games end at both +3/-3 and +7/-7 with equal frequency
# Total empirical mass ~14.8% across all four key numbers
_BASE_KEY_MASS = {
    3: 0.089 / 2,   # ~4.45% at +3
    7: 0.059 / 2,   # ~2.95% at +7
    -3: 0.089 / 2,  # ~4.45% at -3
    -7: 0.059 / 2,  # ~2.95% at -7
}

# Feature flag: enable key number adjustments
KEY_NUMBERS_ENABLED = False


def _conditional_key_mass(mu: float, sigma: float) -> dict[int, float]:
    """Allocate key number mass conditional on predicted mean.
    
    Key number mass is allocated proportionally to the baseline normal density
    at each key number location. This makes the adjustment context-aware:
    when predicted margin is near +7, more mass goes to +7 than -7.
    
    Args:
        mu: Predicted mean margin
        sigma: Standard deviation of margin
    
    Returns:
        Dict mapping key number (±3, ±7) to conditional probability mass
    """
    if not KEY_NUMBERS_ENABLED or sigma <= 0:
        return {}
    
    # Compute baseline density at each key number
    densities = {}
    total_density = 0.0
    for key_val in _BASE_KEY_MASS:
        d = cast(float, stats.norm.pdf(key_val, loc=mu, scale=sigma))
        densities[key_val] = d
        total_density += d
    
    # Allocate mass proportionally to density
    if total_density == 0:
        return {}
    
    total_base_mass = sum(_BASE_KEY_MASS.values())
    conditional_mass = {}
    for key_val, density in densities.items():
        conditional_mass[key_val] = (density / total_density) * total_base_mass
    
    return conditional_mass


def key_number_margin_cdf(x: float, mu: float, sigma: float) -> float:
    """CDF of margin distribution with conditional key number mass.
    
    Args:
        x: Margin value (home - away)
        mu: Mean margin
        sigma: Standard deviation of margin
    
    Returns:
        P(margin <= x) accounting for point mass at key numbers
    """
    if sigma <= 0:
        return 1.0 if x >= mu else 0.0
    
    if not KEY_NUMBERS_ENABLED:
        # Fall back to pure normal
        return cast(float, stats.norm.cdf(x, loc=mu, scale=sigma))
    
    # Get conditional key number masses
    key_masses = _conditional_key_mass(mu, sigma)
    total_key_mass = sum(key_masses.values())
    
    # Start with base normal CDF, scaled to (1 - total_key_mass)
    base_cdf = cast(float, stats.norm.cdf(x, loc=mu, scale=sigma))
    scaled_cdf = base_cdf * (1 - total_key_mass)
    
    # Add point mass for key numbers <= x
    key_mass_below = 0.0
    for key_val, mass in key_masses.items():
        if key_val <= x:
            key_mass_below += mass
    
    return scaled_cdf + key_mass_below


def key_number_margin_prob(low: float, high: float, mu: float, sigma: float) -> float:
    """P(low < margin <= high) with conditional key number mass.
    
    Args:
        low: Lower bound (exclusive)
        high: Upper bound (inclusive)
        mu: Mean margin
        sigma: Standard deviation of margin
    
    Returns:
        Probability mass in (low, high]
    """
    if sigma <= 0:
        return 1.0 if low < mu <= high else 0.0
    
    if not KEY_NUMBERS_ENABLED:
        # Fall back to pure normal
        cdf_high = cast(float, stats.norm.cdf(high, loc=mu, scale=sigma))
        cdf_low = cast(float, stats.norm.cdf(low, loc=mu, scale=sigma))
        return cdf_high - cdf_low
    
    # Get conditional key number masses
    key_masses = _conditional_key_mass(mu, sigma)
    total_key_mass = sum(key_masses.values())
    
    # Check if any key numbers fall in the interval
    point_mass = 0.0
    for key_val, mass in key_masses.items():
        if low < key_val <= high:
            point_mass += mass
    
    # Continuous probability from scaled normal
    cdf_high = cast(float, stats.norm.cdf(high, loc=mu, scale=sigma))
    cdf_low = cast(float, stats.norm.cdf(low, loc=mu, scale=sigma))
    base_prob = cdf_high - cdf_low
    continuous_prob = base_prob * (1 - total_key_mass)
    
    return continuous_prob + point_mass


def spread_cover_probability(
    predicted_margin: float,
    margin_sigma: float, 
    spread_line: float
) -> tuple[float, float]:
    """Probability of covering the spread with conditional key number awareness.
    
    Args:
        predicted_margin: Expected margin (home - away)
        margin_sigma: Standard deviation of margin
        spread_line: Spread line (home team handicap, negative means favorite)
    
    Returns:
        (p_cover, p_push) where p_cover is P(margin > -spread_line)
        and p_push is P(margin == -spread_line) on whole-number lines
        
    Note: Spread line is the handicap. Home covers if actual margin beats -spread_line.
    E.g., home -3.5 means home must win by more than 3.5, so margin > 3.5 = margin > -(-3.5).
    
    When KEY_NUMBERS_ENABLED=False, matches board_pricing.cover_probs behavior:
    whole-number lines get push mass P(|X| < 0.5) from normal distribution.
    
    When KEY_NUMBERS_ENABLED=True, uses key_number_margin_cdf which already includes
    point mass at key numbers, so p_cover = 1 - CDF(threshold) without subtracting p_push.
    """
    if margin_sigma <= 0:
        p_cover = 1.0 if predicted_margin > -spread_line else 0.0
        p_push = 1.0 if predicted_margin == -spread_line else 0.0
        return (p_cover, p_push)
    
    # Cover threshold: negate the spread line
    # If spread is -3.5 (home favored), home covers if margin > 3.5
    cover_threshold = -spread_line
    
    # Check if this is a whole-number line
    threshold_int = round(cover_threshold)
    is_integer_line = abs(cover_threshold - threshold_int) < 1e-9
    
    if not KEY_NUMBERS_ENABLED:
        # Match main's board_pricing.cover_probs: normal with push on whole-number lines
        # edge_pts = predicted_margin - cover_threshold
        # (margin is home-away, threshold is where push happens)
        edge_pts = predicted_margin - cover_threshold
        s = margin_sigma
        
        if is_integer_line:
            # Push mass: P(|X| < 0.5) where X ~ N(edge_pts, s)
            # = P(-0.5 < X < 0.5) = CDF(0.5) - CDF(-0.5)
            cdf_plus = cast(float, stats.norm.cdf(0.5, loc=edge_pts, scale=s))
            cdf_minus = cast(float, stats.norm.cdf(-0.5, loc=edge_pts, scale=s))
            p_push = cdf_plus - cdf_minus
            
            # Win probability (no push): P(X > 0.5)
            p_win_no_push = 1.0 - cdf_plus
            
            # Cover probability (among non-push outcomes)
            p_cover = p_win_no_push / (1.0 - p_push) if p_push < 1.0 else 0.5
            return (p_cover, p_push)
        else:
            # Half-point line: no push, pure normal
            p_not_cover = cast(float, stats.norm.cdf(0.0, loc=edge_pts, scale=s))
            return (1.0 - p_not_cover, 0.0)
    
    # KEY_NUMBERS_ENABLED=True: use key_number_margin_cdf
    # The CDF already accounts for point mass at key numbers, so:
    # P(margin > threshold) = 1 - P(margin <= threshold) = 1 - CDF(threshold)
    # Do NOT subtract p_push separately (it's already in the CDF)
    p_le_threshold = key_number_margin_cdf(cover_threshold, predicted_margin, margin_sigma)
    
    # Push probability: point mass at the threshold (only at key numbers ±3, ±7)
    key_masses = _conditional_key_mass(predicted_margin, margin_sigma)
    p_push = key_masses.get(threshold_int, 0.0) if is_integer_line else 0.0
    
    # Cover: P(margin > threshold) = 1 - CDF(threshold)
    # The CDF includes point mass, so this is correct
    p_cover = 1.0 - p_le_threshold
    
    return (p_cover, p_push)


def total_over_probability(
    predicted_total: float,
    total_sigma: float,
    total_line: float
) -> tuple[float, float]:
    """Probability of going over the total.
    
    Args:
        predicted_total: Expected total points
        total_sigma: Standard deviation of total
        total_line: Total line
    
    Returns:
        (p_over, p_push) where p_over is P(total > total_line)
    """
    # Totals don't have key numbers like spreads do, use pure normal
    if total_sigma <= 0:
        p_over = 1.0 if predicted_total > total_line else 0.0
        p_push = 1.0 if predicted_total == total_line else 0.0
        return (p_over, p_push)
    
    p_push = 0.0  # Pushes on totals are rare (half-point lines)
    p_over = 1.0 - cast(float, stats.norm.cdf(total_line, loc=predicted_total, scale=total_sigma))
    
    return (p_over, p_push)


def joint_score_distribution_params(
    mu_home: float,
    mu_away: float,
    sigma_home: float,
    sigma_away: float,
    rho: float,
) -> dict[str, float]:
    """Compute margin and total distribution parameters from joint score model.
    
    Args:
        mu_home: Expected home team score
        mu_away: Expected away team score
        sigma_home: Std dev of home team score
        sigma_away: Std dev of away team score
        rho: Correlation between home and away scores
    
    Returns:
        Dict with margin_mu, margin_sigma, total_mu, total_sigma
    """
    margin_mu = mu_home - mu_away
    total_mu = mu_home + mu_away
    
    # Variance formulas from bivariate normal
    margin_var = sigma_home**2 + sigma_away**2 - 2 * rho * sigma_home * sigma_away
    total_var = sigma_home**2 + sigma_away**2 + 2 * rho * sigma_home * sigma_away
    
    margin_sigma = math.sqrt(max(0.0, margin_var))
    total_sigma = math.sqrt(max(0.0, total_var))
    
    return {
        "margin_mu": margin_mu,
        "margin_sigma": margin_sigma,
        "total_mu": total_mu,
        "total_sigma": total_sigma,
    }
