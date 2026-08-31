"""Locked production families. Research locks are not staking policies."""

from gbsv_nfl.domain.markets import Market, Segment

MODEL_VERSION = "pred-v1.0.0"

# Locked 2026-08-30 bake-offs. Do not silently change.
FG_ML_FAMILY = "blend"
H1_ML_FAMILY = "market_implied"
DEFAULT_FAMILY = "research_pass"
UNAVAILABLE_FAMILY = "unavailable"

FG_ML_KEEP_LOGLOSS = 0.623
H1_MARKET_KEEP_LOGLOSS = 0.651
FG_CLV_BEAT_CLOSE = 0.478
H1_CLV_BEAT_CLOSE = 0.458
STAKING_CLV_GATE = 0.50


def locked_family(segment: Segment, market: Market) -> str:
    if segment is Segment.FULL_GAME and market is Market.MONEYLINE:
        return FG_ML_FAMILY
    if segment is Segment.FIRST_HALF and market is Market.MONEYLINE:
        return H1_ML_FAMILY
    if segment is Segment.FIRST_QUARTER:
        return UNAVAILABLE_FAMILY
    if market in {Market.AWAY_TEAM_TOTAL, Market.HOME_TEAM_TOTAL}:
        return UNAVAILABLE_FAMILY
    return DEFAULT_FAMILY


def staking_allowed(*, beat_close_rate: float | None, sample_n: int) -> bool:
    return (
        beat_close_rate is not None
        and beat_close_rate > STAKING_CLV_GATE
        and sample_n > 0
    )
