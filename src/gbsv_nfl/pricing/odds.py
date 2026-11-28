"""Pure sportsbook price transformations."""


def american_to_decimal(price: int) -> float:
    if price == 0:
        raise ValueError("American odds cannot be zero")
    return 1 + (price / 100 if price > 0 else 100 / abs(price))


def decimal_to_american(price: float) -> int:
    if price <= 1:
        raise ValueError("Decimal odds must be greater than one")
    value = 100 * (price - 1) if price >= 2 else -100 / (price - 1)
    return round(value)


def implied_probability(decimal_price: float) -> float:
    if decimal_price <= 1:
        raise ValueError("Decimal odds must be greater than one")
    return 1 / decimal_price


def proportional_no_vig(decimal_prices: tuple[float, ...]) -> tuple[float, ...]:
    if len(decimal_prices) < 2:
        raise ValueError("at least two prices are required to remove vig")
    raw = tuple(implied_probability(price) for price in decimal_prices)
    overround = sum(raw)
    return tuple(probability / overround for probability in raw)
