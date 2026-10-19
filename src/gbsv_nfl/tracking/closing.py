"""Attach comparable same-book closing quotes to paper-trading ledger records."""

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.pricing.odds import implied_probability, proportional_no_vig
from gbsv_nfl.pricing.sides import SideKey
from gbsv_nfl.pricing.snapshots import latest_two_sided_quotes, market_sides
from gbsv_nfl.tracking.ledger import CLV_METHOD, BetRecordStore

logger = logging.getLogger(__name__)


def attach_closing_lines(
    data_dir: Path,
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    kickoff_utc: datetime,
    home_team_id: str,
    away_team_id: str,
    store: BetRecordStore | None = None,
    max_quote_age_hours: float = 3.0,
) -> int:
    """Attach the selected side from the original book's last complete closing snapshot.

    Closing observations must be inside ``max_quote_age_hours`` of kickoff and later
    than publication. A moved line can yield points CLV; probability CLV additionally
    requires the entry and close to share the same line and two-sided probabilities.
    Missing legacy selection identity is reported unavailable, never inferred.
    """
    store = store if store is not None else BetRecordStore(data_dir)
    records = store.for_game(game_id)
    updated_count = 0
    for record in records:
        if record.clv_method == CLV_METHOD and record.closing_source != "board_last_publish":
            continue
        segment, market = Segment(record.segment), Market(record.market)
        sides = market_sides(market)
        if record.selection_side not in sides:
            logger.warning(
                "CLV unavailable for bet %s: selection side was not recorded", record.bet_id
            )
            continue
        selection_side = cast(SideKey, record.selection_side)
        relevant = [
            obs
            for obs in observations
            if obs.game_id == game_id
            and obs.segment is segment
            and obs.market is market
            and obs.bookmaker == record.bookmaker
            and (record.quote_provider is None or obs.provider == record.quote_provider)
            and (
                record.quote_provider_event_id is None
                or obs.provider_event_id == record.quote_provider_event_id
            )
            and is_pre_event_available(obs, as_of_utc=kickoff_utc, kickoff_utc=kickoff_utc)
            and obs.provider_timestamp_utc >= kickoff_utc - timedelta(hours=max_quote_age_hours)
        ]
        snapshot = latest_two_sided_quotes(
            relevant, market=market, home_team_id=home_team_id, away_team_id=away_team_id
        ).get(record.bookmaker)
        if snapshot is None:
            continue
        closing = snapshot[selection_side]
        if closing.provider_timestamp_utc <= record.published_at_utc:
            continue
        if (
            record.closing_source == "board_last_publish"
            and record.closing_timestamp_utc is not None
            and closing.provider_timestamp_utc < record.closing_timestamp_utc
        ):
            continue
        probabilities = proportional_no_vig(tuple(snapshot[side].decimal_price for side in sides))
        updated = store.update_closing(
            record.bet_id,
            closing_bookmaker=closing.bookmaker,
            closing_line=closing.line,
            closing_american_price=closing.american_price,
            closing_implied_probability=implied_probability(closing.decimal_price),
            closing_timestamp_utc=closing.provider_timestamp_utc,
            closing_selection_side=selection_side,
            closing_no_vig_probability=probabilities[sides.index(selection_side)],
        )
        updated_count += int(updated)
    logger.info(
        "Attached closing lines to %d/%d bets for game %s", updated_count, len(records), game_id
    )
    return updated_count
