import pytest

from gbsv_nfl.pricing.odds import (
    american_to_decimal,
    decimal_to_american,
    implied_probability,
    proportional_no_vig,
)


def test_price_conversions() -> None:
    assert american_to_decimal(150) == 2.5
    assert american_to_decimal(-200) == 1.5
    assert decimal_to_american(2.5) == 150
    assert decimal_to_american(1.5) == -200
    assert implied_probability(2.0) == 0.5


def test_proportional_no_vig_sums_to_one() -> None:
    probabilities = proportional_no_vig((1.91, 1.91))
    assert probabilities == pytest.approx((0.5, 0.5))


@pytest.mark.parametrize("value", [0, 1])
def test_invalid_prices_are_rejected(value: int) -> None:
    with pytest.raises(ValueError):
        american_to_decimal(0)
    with pytest.raises(ValueError):
        decimal_to_american(value)
    with pytest.raises(ValueError):
        implied_probability(value)
    with pytest.raises(ValueError):
        proportional_no_vig((2.0,))
