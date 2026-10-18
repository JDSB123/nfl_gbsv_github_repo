"""Grade paper-trading ledger records after game results are available."""

import logging
from datetime import datetime
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.tracking.ledger import BetRecordStore

logger = logging.getLogger(__name__)


def grade_game_bets(
    data_dir: Path,
    *,
    game_id: str,
    fg_home: int,
    fg_away: int,
    h1_home: int | None = None,
    h1_away: int | None = None,
    q1_home: int | None = None,
    q1_away: int | None = None,
    graded_at_utc: datetime | None = None,
    store: BetRecordStore | None = None,
) -> int:
    """Grade all bets for a completed game; returns count of graded bets.

    Args:
        data_dir: Data directory containing bet ledger
        game_id: Game identifier
        fg_home: Full game home team score
        fg_away: Full game away team score
        h1_home: First half home team score (optional)
        h1_away: First half away team score (optional)
        q1_home: First quarter home team score (optional)
        q1_away: First quarter away team score (optional)
        graded_at_utc: Timestamp of grading (defaults to now)
    """
    from datetime import UTC

    graded_at = (graded_at_utc or datetime.now(UTC)).astimezone(UTC)
    store = store if store is not None else BetRecordStore(data_dir)
    records = store.for_game(game_id)

    if not records:
        logger.debug("No bet records found for game %s", game_id)
        return 0

    graded_count = 0
    for record in records:
        if record.result is not None:
            continue

        segment = Segment(record.segment)
        market = Market(record.market)

        segment_home, segment_away = _get_segment_scores(
            segment, fg_home, fg_away, h1_home, h1_away, q1_home, q1_away
        )

        if segment_home is None or segment_away is None:
            logger.warning(
                "Cannot grade bet %s: segment %s scores not available",
                record.bet_id,
                segment.value,
            )
            continue

        result_status, won = _grade_bet(
            market=market,
            line=record.line,
            segment_home=segment_home,
            segment_away=segment_away,
        )

        updated = store.update_result(
            record.bet_id,
            result=result_status,
            result_home_score=fg_home,
            result_away_score=fg_away,
            result_segment_home=segment_home,
            result_segment_away=segment_away,
            won=won,
            graded_at_utc=graded_at,
        )
        if updated:
            graded_count += 1

    logger.info("Graded %d/%d bets for game %s", graded_count, len(records), game_id)
    return graded_count


def _get_segment_scores(
    segment: Segment,
    fg_home: int,
    fg_away: int,
    h1_home: int | None,
    h1_away: int | None,
    q1_home: int | None,
    q1_away: int | None,
) -> tuple[int | None, int | None]:
    """Get home and away scores for the given segment."""
    if segment is Segment.FULL_GAME:
        return fg_home, fg_away
    if segment is Segment.FIRST_HALF:
        return h1_home, h1_away
    if segment is Segment.FIRST_QUARTER:
        return q1_home, q1_away
    return None, None


def _grade_bet(
    market: Market, line: float | None, segment_home: int, segment_away: int
) -> tuple[str, bool | None]:
    """Grade a single bet; returns (result_status, won).

    Returns:
        result_status: "win", "loss", "push", or "void"
        won: True/False for decided bets, None for push/void
    """
    if line is None:
        if market is Market.MONEYLINE:
            if segment_home > segment_away:
                return "win", True
            if segment_away > segment_home:
                return "loss", False
            return "push", None
        return "void", None

    if market is Market.SPREAD:
        adjusted_home = segment_home + line
        if abs(adjusted_home - segment_away) < 0.01:
            return "push", None
        return ("win", True) if adjusted_home > segment_away else ("loss", False)

    if market is Market.TOTAL:
        total = segment_home + segment_away
        if abs(total - line) < 0.01:
            return "push", None
        return ("win", True) if total > line else ("loss", False)

    if market is Market.HOME_TEAM_TOTAL:
        if abs(segment_home - line) < 0.01:
            return "push", None
        return ("win", True) if segment_home > line else ("loss", False)

    if market is Market.AWAY_TEAM_TOTAL:
        if abs(segment_away - line) < 0.01:
            return "push", None
        return ("win", True) if segment_away > line else ("loss", False)

    return "void", None
