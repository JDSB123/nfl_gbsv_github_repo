"""Live fires: the owner's production decision of 2026-12-05.

The owner chose to run fires as live production instead of research: a fire rated
``min_live_rating(market)`` or higher on a full-game market (2+, moneyline 3+ per the
owner's decision of 2026-12-06) is an official pick, staked 1 unit on
paper (no real money), and the board/card carry no "research" status or wording for it.

What does not change:
* Data-quality blocks (QB, weather, stale quote, no line/price) stay unrated.
* 1H/1Q edges stay withheld (no validated segment skill), so they never become picks.
* The evidence rule keeps running: a market whose settled live picks lose to the closing
  line (``fire_status`` FIRE_SUSPENDED) is pulled from the board automatically.
* Nothing claims validation: ``validated_vs_market`` stays False until the evidence rule
  says FIRE_VALIDATED.

Kill switch: ``GBSV_NFL_FIRES_LIVE=false`` restores the research labels and PASS staking.
"""

from __future__ import annotations

import os

OWNER_DECISION = "owner_live_fires_2026_12_05"
ENV = "GBSV_NFL_FIRES_LIVE"
MIN_LIVE_RATING = 2
# Owner decision 2026-12-06: full-game moneyline needs fire 3+ to be a pick; every other
# market stays at 2+. ``fire_status`` (the evidence rule) is unchanged.
MIN_LIVE_RATING_BY_MARKET: dict[str, int] = {"moneyline": 3}
STAKE_TYPE = "paper"
STAKE_UNITS = 1.0
# Gate reasons that only say "not proven against the line" (model validation). Live mode
# turns these into live picks; every other gate reason (data quality, no skill) still blocks.
MODEL_VALIDATION_REASONS = frozenset(
    {
        "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET",
        "REQUIRES_REVALIDATION",
    }
)


def min_live_rating(market: str) -> int:
    """The fire rating a market needs to be a live pick."""
    return MIN_LIVE_RATING_BY_MARKET.get(market, MIN_LIVE_RATING)


def enabled() -> bool:
    """Live fires are on unless the kill switch says otherwise."""
    return os.environ.get(ENV, "true").strip().lower() not in {"0", "false", "off", "no"}
