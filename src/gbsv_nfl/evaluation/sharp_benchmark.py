"""Sharp benchmark: Pinnacle close → exchange close (liquidity-weighted) → no-vig consensus.

Closing line value (CLV) benchmark priority order per user requirements (Oct 11 2026):
1. Pinnacle closing line (sharpest, most efficient)
2. Exchange closing lines (liquidity-weighted where bet limits are present)
3. No-vig consensus of available closing lines

This module provides the benchmark resolution logic for CLV calculations and
model skill evaluation against the sharpest available market price.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from gbsv_nfl.canonical.bookmakers import BookClass, book_class
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.pricing.odds import proportional_no_vig
from gbsv_nfl.pricing.sides import SideKey, classify_quote_side

SelectionSide = Literal["home", "away", "over", "under"]


@dataclass(frozen=True, slots=True)
class SharpBenchmark:
    """Sharp benchmark for one game/segment/market/selection."""

    available: bool
    reason: str | None
    segment: str
    market: str
    selection_side: SelectionSide
    benchmark_source: str | None  # "pinnacle_close", "exchange_close", "no_vig_consensus"
    bookmaker: str | None  # Primary bookmaker if single-source
    line: float | None
    close_timestamp_utc: str | None
    no_vig_probability: float | None
    
    # Exchange-specific fields
    exchange_bookmakers: tuple[str, ...] | None = None
    exchange_weighted_probability: float | None = None


def resolve_sharp_benchmark(
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    segment: Segment,
    market: Market,
    selection_side: SelectionSide,
    home_team_id: str,
    away_team_id: str,
    kickoff_utc: datetime,
) -> SharpBenchmark:
    """Resolve the sharpest available closing line in priority order.
    
    Priority:
    1. Pinnacle closing line (two-sided, pre-kickoff, most recent)
    2. Exchange closing lines (liquidity-weighted if limits available)
    3. No-vig consensus (all available sharp/reduced-juice books)
    """
    expected_sides = _market_sides(market)
    if selection_side not in expected_sides:
        raise ValueError(
            f"selection_side={selection_side!r} is invalid for market={market.value}"
        )
    
    # Filter pre-event observations for this cell
    cell_obs = [
        obs for obs in observations
        if obs.game_id == game_id
        and obs.segment is segment
        and obs.market is market
        and is_pre_event_available(obs, as_of_utc=kickoff_utc, kickoff_utc=kickoff_utc)
    ]
    
    if not cell_obs:
        return _unavailable(segment, market, selection_side, "no pre-event observations")
    
    # 1. Try Pinnacle close
    pinnacle_result = _try_pinnacle_close(
        cell_obs, expected_sides, selection_side, home_team_id, away_team_id
    )
    if pinnacle_result.available:
        return pinnacle_result
    
    # 2. Try exchange close (liquidity-weighted if limits present)
    exchange_result = _try_exchange_close(
        cell_obs, expected_sides, selection_side, home_team_id, away_team_id
    )
    if exchange_result.available:
        return exchange_result
    
    # 3. Fall back to no-vig consensus
    consensus_result = _try_no_vig_consensus(
        cell_obs, expected_sides, selection_side, home_team_id, away_team_id
    )
    return consensus_result


def _try_pinnacle_close(
    observations: list[OddsObservation],
    expected_sides: tuple[SideKey, SideKey],
    selection_side: SelectionSide,
    home_team_id: str,
    away_team_id: str,
) -> SharpBenchmark:
    """Try to resolve Pinnacle closing line (two-sided, most recent pre-kickoff)."""
    pinnacle_obs = [obs for obs in observations if obs.bookmaker == "pinnacle"]
    if not pinnacle_obs:
        return _unavailable_partial(
            observations[0].segment.value,
            observations[0].market.value,
            selection_side,
            "no Pinnacle observations",
        )
    
    # Group by timestamp and check for two-sided snapshots at same line
    snapshots: dict[datetime, dict[SideKey, OddsObservation]] = {}
    for obs in pinnacle_obs:
        side = classify_quote_side(obs, home_team_id=home_team_id, away_team_id=away_team_id)
        if side not in expected_sides:
            continue
        snapshots.setdefault(obs.provider_timestamp_utc, {})[side] = obs
    
    complete = [
        (timestamp, snapshot)
        for timestamp, snapshot in sorted(snapshots.items())
        if all(side in snapshot for side in expected_sides)
        and _comparable_lines(snapshot, expected_sides, observations[0].market)
    ]
    
    if not complete:
        return _unavailable_partial(
            observations[0].segment.value,
            observations[0].market.value,
            selection_side,
            "no complete two-sided Pinnacle snapshots at same line",
        )
    
    close_timestamp, closing = complete[-1]
    close_line = _primary_line(closing, expected_sides, observations[0].market)
    
    primary, secondary = expected_sides
    close_probabilities = proportional_no_vig(
        (closing[primary].decimal_price, closing[secondary].decimal_price)
    )
    selected_index = 0 if selection_side == primary else 1
    close_probability = close_probabilities[selected_index]
    
    return SharpBenchmark(
        available=True,
        reason=None,
        segment=observations[0].segment.value,
        market=observations[0].market.value,
        selection_side=selection_side,
        benchmark_source="pinnacle_close",
        bookmaker="pinnacle",
        line=close_line,
        close_timestamp_utc=close_timestamp.isoformat(),
        no_vig_probability=close_probability,
    )


def _try_exchange_close(
    observations: list[OddsObservation],
    expected_sides: tuple[SideKey, SideKey],
    selection_side: SelectionSide,
    home_team_id: str,
    away_team_id: str,
) -> SharpBenchmark:
    """Try to resolve exchange closing lines (liquidity-weighted if limits available).
    
    Currently implements simple average; liquidity weighting requires bet limit data
    which is not present in the base odds response. Future enhancement when limit
    data becomes available (Kalshi includes limits in their API responses).
    """
    exchange_obs = [
        obs for obs in observations
        if book_class(obs.bookmaker) is BookClass.EXCHANGE
    ]
    if not exchange_obs:
        return _unavailable_partial(
            observations[0].segment.value,
            observations[0].market.value,
            selection_side,
            "no exchange observations",
        )
    
    # Group by bookmaker and find most recent two-sided snapshot per exchange
    exchange_closes: dict[str, tuple[datetime, dict[SideKey, OddsObservation]]] = {}
    
    for bookmaker in {obs.bookmaker for obs in exchange_obs}:
        book_obs = [obs for obs in exchange_obs if obs.bookmaker == bookmaker]
        snapshots: dict[datetime, dict[SideKey, OddsObservation]] = {}
        
        for obs in book_obs:
            side = classify_quote_side(obs, home_team_id=home_team_id, away_team_id=away_team_id)
            if side not in expected_sides:
                continue
            snapshots.setdefault(obs.provider_timestamp_utc, {})[side] = obs
        
        complete = [
            (timestamp, snapshot)
            for timestamp, snapshot in sorted(snapshots.items())
            if all(side in snapshot for side in expected_sides)
            and _comparable_lines(snapshot, expected_sides, observations[0].market)
        ]
        
        if complete:
            exchange_closes[bookmaker] = complete[-1]
    
    if not exchange_closes:
        return _unavailable_partial(
            observations[0].segment.value,
            observations[0].market.value,
            selection_side,
            "no complete two-sided exchange closing snapshots",
        )
    
    # Simple average for now; liquidity weighting requires bet limit data
    primary, secondary = expected_sides
    probabilities: list[float] = []
    
    for _timestamp, snapshot in exchange_closes.values():
        probs = proportional_no_vig(
            (snapshot[primary].decimal_price, snapshot[secondary].decimal_price)
        )
        selected_index = 0 if selection_side == primary else 1
        probabilities.append(probs[selected_index])
    
    avg_probability = sum(probabilities) / len(probabilities)
    most_recent_timestamp = max(ts for ts, _ in exchange_closes.values())
    
    # Use the most recent snapshot's line as representative
    _, representative_snapshot = max(
        exchange_closes.values(), key=lambda x: x[0]
    )
    rep_line = _primary_line(representative_snapshot, expected_sides, observations[0].market)
    
    return SharpBenchmark(
        available=True,
        reason=None,
        segment=observations[0].segment.value,
        market=observations[0].market.value,
        selection_side=selection_side,
        benchmark_source="exchange_close",
        bookmaker=None,  # Multiple exchanges
        line=rep_line,
        close_timestamp_utc=most_recent_timestamp.isoformat(),
        no_vig_probability=avg_probability,
        exchange_bookmakers=tuple(sorted(exchange_closes.keys())),
        exchange_weighted_probability=avg_probability,  # Simple average for now
    )


def _try_no_vig_consensus(
    observations: list[OddsObservation],
    expected_sides: tuple[SideKey, SideKey],
    selection_side: SelectionSide,
    home_team_id: str,
    away_team_id: str,
) -> SharpBenchmark:
    """No-vig consensus of all sharp/reduced-juice closing lines."""
    sharp_obs = [
        obs for obs in observations
        if book_class(obs.bookmaker) in {BookClass.SHARP, BookClass.REDUCED_JUICE}
    ]
    if not sharp_obs:
        return _unavailable_partial(
            observations[0].segment.value,
            observations[0].market.value,
            selection_side,
            "no sharp or reduced-juice observations available",
        )
    
    # Find most recent two-sided snapshot per bookmaker
    book_closes: dict[str, tuple[datetime, dict[SideKey, OddsObservation]]] = {}
    
    for bookmaker in {obs.bookmaker for obs in sharp_obs}:
        book_obs = [obs for obs in sharp_obs if obs.bookmaker == bookmaker]
        snapshots: dict[datetime, dict[SideKey, OddsObservation]] = {}
        
        for obs in book_obs:
            side = classify_quote_side(obs, home_team_id=home_team_id, away_team_id=away_team_id)
            if side not in expected_sides:
                continue
            snapshots.setdefault(obs.provider_timestamp_utc, {})[side] = obs
        
        complete = [
            (timestamp, snapshot)
            for timestamp, snapshot in sorted(snapshots.items())
            if all(side in snapshot for side in expected_sides)
            and _comparable_lines(snapshot, expected_sides, observations[0].market)
        ]
        
        if complete:
            book_closes[bookmaker] = complete[-1]
    
    if not book_closes:
        return _unavailable_partial(
            observations[0].segment.value,
            observations[0].market.value,
            selection_side,
            "no complete two-sided sharp/reduced-juice closing snapshots",
        )
    
    # Consensus: average no-vig probabilities
    primary, secondary = expected_sides
    probabilities: list[float] = []
    
    for _timestamp, snapshot in book_closes.values():
        probs = proportional_no_vig(
            (snapshot[primary].decimal_price, snapshot[secondary].decimal_price)
        )
        selected_index = 0 if selection_side == primary else 1
        probabilities.append(probs[selected_index])
    
    consensus_probability = sum(probabilities) / len(probabilities)
    most_recent_timestamp = max(ts for ts, _ in book_closes.values())
    
    _, representative_snapshot = max(book_closes.values(), key=lambda x: x[0])
    rep_line = _primary_line(representative_snapshot, expected_sides, observations[0].market)
    
    return SharpBenchmark(
        available=True,
        reason=None,
        segment=observations[0].segment.value,
        market=observations[0].market.value,
        selection_side=selection_side,
        benchmark_source="no_vig_consensus",
        bookmaker=None,
        line=rep_line,
        close_timestamp_utc=most_recent_timestamp.isoformat(),
        no_vig_probability=consensus_probability,
    )


def _market_sides(market: Market) -> tuple[SideKey, SideKey]:
    if market in {Market.MONEYLINE, Market.SPREAD}:
        return "home", "away"
    return "over", "under"


def _comparable_lines(
    snapshot: dict[SideKey, OddsObservation],
    sides: tuple[SideKey, SideKey],
    market: Market,
) -> bool:
    first, second = (snapshot[side].line for side in sides)
    if market is Market.MONEYLINE:
        return first is None and second is None
    if first is None or second is None:
        return False
    return abs(first + second) < 0.01  # Spread/total opposite sides sum to ~0


def _primary_line(
    snapshot: dict[SideKey, OddsObservation],
    sides: tuple[SideKey, SideKey],
    market: Market,
) -> float | None:
    if market is Market.MONEYLINE:
        return None
    return snapshot[sides[0]].line


def _unavailable(
    segment: str, market: str, selection_side: SelectionSide, reason: str
) -> SharpBenchmark:
    return SharpBenchmark(
        available=False,
        reason=reason,
        segment=segment,
        market=market,
        selection_side=selection_side,
        benchmark_source=None,
        bookmaker=None,
        line=None,
        close_timestamp_utc=None,
        no_vig_probability=None,
    )


def _unavailable_partial(
    segment: str, market: str, selection_side: SelectionSide, reason: str
) -> SharpBenchmark:
    """Unavailable result preserving segment/market from observations."""
    return SharpBenchmark(
        available=False,
        reason=reason,
        segment=segment,
        market=market,
        selection_side=selection_side,
        benchmark_source=None,
        bookmaker=None,
        line=None,
        close_timestamp_utc=None,
        no_vig_probability=None,
    )
