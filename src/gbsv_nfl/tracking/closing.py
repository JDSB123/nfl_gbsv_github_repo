"""Attach closing lines to paper-trading ledger records."""

import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.pricing.odds import american_to_decimal, implied_probability
from gbsv_nfl.pricing.sides import SideKey, classify_quote_side
from gbsv_nfl.tracking.ledger import BetRecordStore

logger = logging.getLogger(__name__)

PINNACLE_BOOKMAKER = "pinnacle"


def attach_closing_lines(
    data_dir: Path,
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    kickoff_utc: datetime,
    home_team_id: str,
    away_team_id: str,
    store: BetRecordStore | None = None,
) -> int:
    """Attach closing lines to existing bet records for a game; returns update count.

    Closing line priority:
    1. Pinnacle (sharpest line, in eu region)
    2. Consensus of all available books

    Closing line is the last pre-kickoff two-sided quote on the same line.
    """
    store = store if store is not None else BetRecordStore(data_dir)
    records = store.for_game(game_id)
    if not records:
        logger.debug("No bet records found for game %s", game_id)
        return 0

    updated_count = 0
    for record in records:
        # A board-publish close is provisional; the observation close replaces it.
        if record.closing_bookmaker is not None and record.closing_source != "board_last_publish":
            continue

        segment = Segment(record.segment)
        market = Market(record.market)

        closing = _find_closing_line(
            observations,
            game_id=game_id,
            segment=segment,
            market=market,
            kickoff_utc=kickoff_utc,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            published_line=record.line,
        )

        if closing is None:
            logger.debug(
                "No closing line found for bet %s (game=%s, segment=%s, market=%s)",
                record.bet_id,
                game_id,
                record.segment,
                record.market,
            )
            continue

        implied_prob = None
        if closing.american_price is not None:
            try:
                decimal = american_to_decimal(closing.american_price)
                implied_prob = implied_probability(decimal)
            except ValueError:
                pass

        updated = store.update_closing(
            record.bet_id,
            closing_bookmaker=closing.bookmaker,
            closing_line=closing.line,
            closing_american_price=closing.american_price,
            closing_implied_probability=implied_prob,
            closing_timestamp_utc=closing.provider_timestamp_utc,
        )
        if updated:
            updated_count += 1

    logger.info(
        "Attached closing lines to %d/%d bets for game %s", updated_count, len(records), game_id
    )
    return updated_count


def _find_closing_line(
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    segment: Segment,
    market: Market,
    kickoff_utc: datetime,
    home_team_id: str,
    away_team_id: str,
    published_line: float | None,
) -> OddsObservation | None:
    """Find closing line: prefer Pinnacle, fallback to consensus of latest pre-kickoff quotes."""
    relevant = [
        obs
        for obs in observations
        if obs.game_id == game_id
        and obs.segment is segment
        and obs.market is market
        and is_pre_event_available(obs, as_of_utc=kickoff_utc, kickoff_utc=kickoff_utc)
    ]

    if not relevant:
        return None

    pinnacle_observations = [obs for obs in relevant if obs.bookmaker == PINNACLE_BOOKMAKER]
    if pinnacle_observations:
        pinnacle_snapshots = _group_by_timestamp(
            pinnacle_observations, home_team_id, away_team_id, market
        )
        if pinnacle_snapshots:
            latest_timestamp = max(pinnacle_snapshots.keys())
            latest_snapshot = pinnacle_snapshots[latest_timestamp]
            if published_line is not None:
                matching = _find_matching_line(latest_snapshot, published_line)
                if matching is not None:
                    return matching
            return _select_representative(latest_snapshot)

    all_snapshots = _group_by_timestamp(relevant, home_team_id, away_team_id, market)
    if not all_snapshots:
        return None

    latest_timestamp = max(all_snapshots.keys())
    latest_snapshot = all_snapshots[latest_timestamp]
    if published_line is not None:
        matching = _find_matching_line(latest_snapshot, published_line)
        if matching is not None:
            return matching
    return _select_representative(latest_snapshot)


def _group_by_timestamp(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
    market: Market,
) -> dict[datetime, dict[SideKey, OddsObservation]]:
    """Group observations by timestamp and side."""
    expected_sides = _market_sides(market)
    snapshots: dict[datetime, dict[SideKey, OddsObservation]] = {}
    for obs in observations:
        side = classify_quote_side(obs, home_team_id=home_team_id, away_team_id=away_team_id)
        if side not in expected_sides:
            continue
        snapshots.setdefault(obs.provider_timestamp_utc, {})[side] = obs
    return snapshots


def _market_sides(market: Market) -> frozenset[SideKey]:
    """Return expected sides for a market."""
    if market in {Market.SPREAD, Market.MONEYLINE}:
        return frozenset({"home", "away"})
    if market in {Market.TOTAL, Market.AWAY_TEAM_TOTAL, Market.HOME_TEAM_TOTAL}:
        return frozenset({"over", "under"})
    raise ValueError(f"Unsupported market: {market}")


def _find_matching_line(
    snapshot: dict[SideKey, OddsObservation], target_line: float
) -> OddsObservation | None:
    """Find observation in snapshot matching the target line."""
    for obs in snapshot.values():
        if obs.line is not None and abs(obs.line - target_line) < 0.01:
            return obs
    return None


def _select_representative(snapshot: dict[SideKey, OddsObservation]) -> OddsObservation:
    """Select a representative observation from a snapshot."""
    return next(iter(snapshot.values()))
