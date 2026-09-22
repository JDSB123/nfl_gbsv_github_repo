import math

import pytest

from gbsv_nfl.models.normal_outcome import (
    OutcomeProbability,
    cover_probability,
    over_probability,
)


def test_half_line_has_no_push_mass_and_is_symmetric() -> None:
    # home handicap -2.5 -> home must win by 3+; margin mean exactly 2.5 is a coin flip
    result = cover_probability(mu=2.5, sigma=7.0, home_handicap=-2.5)
    assert isinstance(result, OutcomeProbability)
    assert result.p_push == 0.0
    assert result.p_primary == pytest.approx(0.5)
    assert result.method == "normal_residual_continuity"

    favoured = cover_probability(mu=6.0, sigma=7.0, home_handicap=-2.5)
    underdog = cover_probability(mu=-1.0, sigma=7.0, home_handicap=-2.5)
    assert favoured.p_primary > 0.5 > underdog.p_primary


def test_integer_line_assigns_push_mass_and_conditions_on_no_push() -> None:
    result = cover_probability(mu=3.0, sigma=7.0, home_handicap=-3.0)
    assert result.p_push > 0.0
    # symmetric around the threshold -> conditional cover probability is 0.5
    assert result.p_primary == pytest.approx(0.5)
    assert result.p_primary + result.p_push < 1.0 + 1e-12


def test_over_probability_matches_cover_probability_geometry() -> None:
    # total mean 44.5 vs total line 44.5 -> P(total >= 45) with continuity at 44.5
    over = over_probability(mu=44.5, sigma=10.0, total_line=44.5)
    assert over.p_push == 0.0
    assert over.p_primary == pytest.approx(0.5)
    higher = over_probability(mu=50.0, sigma=10.0, total_line=44.5)
    assert higher.p_primary > over.p_primary


def test_probabilities_are_monotone_in_mu() -> None:
    values = [cover_probability(mu, 6.5, -3.5).p_primary for mu in range(-10, 11)]
    assert values == sorted(values)
    assert 0.0 < values[0] < values[-1] < 1.0


@pytest.mark.parametrize(
    ("mu", "sigma"),
    [(math.nan, 7.0), (math.inf, 7.0), (0.0, 0.0), (0.0, -1.0), (0.0, math.nan)],
)
def test_invalid_mu_sigma_raise(mu: float, sigma: float) -> None:
    with pytest.raises(ValueError):
        cover_probability(mu, sigma, -3.0)
    with pytest.raises(ValueError):
        over_probability(mu, sigma, 44.5)
