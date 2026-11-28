"""Attach comparable same-book closing quotes to paper-trading ledger records."""

import logging
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.pricing.odds import implied_probability, proportional_no_vig
from gbsv_nfl.pricing.sides import SideKey, classify_quote_side
from gbsv_nfl.pricing.snapshots import latest_two_sided_quotes, market_sides
from gbsv_nfl.tracking.ledger import CLV_METHOD, BetRecord, BetRecordStore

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
    Legacy records published before selection identity was stored are reconstructed
    only from the same book's own pre-publication quote matching the stored line and
    price (see :func:`recover_legacy_selection_side`); otherwise they stay unavailable.
    """
    store = store if store is not None else BetRecordStore(data_dir)
    records = store.for_game(game_id)
    updated_count = 0
    for record in records:
        if record.clv_method == CLV_METHOD and record.closing_source != "board_last_publish":
            continue
        segment, market = Segment(record.segment), Market(record.market)
        sides = market_sides(market)
        if record.selection_side is None:
            recovered = recover_legacy_selection_side(
                record, observations, home_team_id=home_team_id, away_team_id=away_team_id
            )
            if recovered is not None and store.recover_selection_side(record.bet_id, recovered):
                record = replace(record, selection_side=recovered)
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


def closing_quotes_needed(records: Sequence[BetRecord]) -> bool:
    """Whether ``attach_closing_lines`` could change any of ``records``.

    A record is skipped there when it already has a final same-book CLV, and it can
    only use quotes when its side is known or reconstructible
    (``recover_legacy_selection_side`` needs an integer entry price and, except for
    moneylines, an entry line). When no record qualifies the game's quotes are never
    read: the nightly enrichment read ~3-5 min of SQL per game for records that could
    not be closed (2026-11: every record is a ``N/A`` blocked cell with no price).
    """
    for record in records:
        if record.clv_method == CLV_METHOD and record.closing_source != "board_last_publish":
            continue
        try:
            sides = market_sides(Market(record.market))
            Segment(record.segment)
        except ValueError:
            continue
        if record.selection_side is not None:
            if record.selection_side in sides:
                return True
            continue
        if not isinstance(record.american_price, int):
            continue
        if Market(record.market) is Market.MONEYLINE or record.line is not None:
            return True
    return False


def recover_legacy_selection_side(
    record: BetRecord,
    observations: Sequence[OddsObservation],
    *,
    home_team_id: str,
    away_team_id: str,
) -> SideKey | None:
    """Reconstruct the side of a legacy record from its own book's matching quote.

    Before selection identity was stored, the board displayed the primary side
    (home for spread/moneyline, over for totals) whenever the cell had any primary
    quote, and only fell back to the complementary side otherwise. The stored entry
    line and price therefore identify the side: an observation from the same book,
    game, segment and market, available at or before publication, at exactly the
    stored line and American price. A primary-side match wins (that is what the board
    displayed); a complementary-only match yields the complementary side. No match
    returns ``None`` and the record stays explicitly unavailable.
    """
    if record.selection_side is not None or not isinstance(record.american_price, int):
        return None
    try:
        segment, market = Segment(record.segment), Market(record.market)
    except ValueError:
        return None
    if market is not Market.MONEYLINE and record.line is None:
        return None
    sides = market_sides(market)
    matched: set[SideKey] = set()
    for obs in observations:
        if (
            obs.game_id != record.game_id
            or obs.segment is not segment
            or obs.market is not market
            or obs.bookmaker != record.bookmaker
            or obs.american_price != record.american_price
            or obs.provider_timestamp_utc > record.published_at_utc
            or obs.ingested_at_utc > record.published_at_utc
        ):
            continue
        if market is Market.MONEYLINE:
            if obs.line is not None:
                continue
        elif obs.line is None or abs(obs.line - cast(float, record.line)) > 1e-9:
            continue
        side = classify_quote_side(obs, home_team_id=home_team_id, away_team_id=away_team_id)
        if side in sides:
            matched.add(side)
    if sides[0] in matched:
        return sides[0]
    if matched == {sides[1]}:
        return sides[1]
    return None
