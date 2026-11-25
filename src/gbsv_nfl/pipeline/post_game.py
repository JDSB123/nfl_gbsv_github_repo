"""Post-game ledger enrichment: attach closing lines and grade bets."""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.tracking.closing import attach_closing_lines, closing_quotes_needed
from gbsv_nfl.tracking.grading import grade_game_bets
from gbsv_nfl.tracking.ledger import BetRecordStore

# Season-long lines can be captured months before kickoff.
CLOSING_LOOKBACK_DAYS = 400

logger = logging.getLogger(__name__)


def enrich_completed_games(
    data_dir: Path,
    *,
    season: int,
    lookback_days: int = 7,
) -> dict[str, int]:
    """Attach closing lines and grade bets for recently completed games.

    Args:
        data_dir: Data directory
        season: NFL season
        lookback_days: How many days back to check for completed games

    Returns:
        Dictionary with enrichment counts
    """
    raw_store = RawObjectStore(data_dir)
    obs_store = create_observation_store(data_dir)

    schedule = NflverseSchedules(raw_store).fetch(season)
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=lookback_days)

    completed = [
        record
        for record in schedule.records
        if record.game.status == GameStatus.FINAL
        and record.game.scheduled_start_utc >= cutoff
        and record.game.scheduled_start_utc <= now
    ]

    if not completed:
        logger.info("No completed games in last %d days for season %d", lookback_days, season)
        return {"closing_lines_attached": 0, "bets_graded": 0, "games_processed": 0}

    # Read only each completed game's quotes. obs_store.all() materialised the
    # whole SQL store and OOM'd the 2 GB Flex worker after training (exit 137).
    closing_count = 0
    grading_count = 0
    skipped_quote_reads = 0

    # Apply every closing/grade update to ONE downloaded ledger copy and upload
    # once. Per-bet blob round-trips (53+ MB download each) ran the daily run into
    # its 2h timeout. Quotes are still read one game at a time (memory bound).
    ledger = BetRecordStore(data_dir)
    with ledger.batch():
        for record in completed:
            try:
                # Read the game's quotes only when some record can take a closing line.
                if closing_quotes_needed(ledger.for_game(record.game.game_id)):
                    kickoff = record.game.scheduled_start_utc
                    observations = tuple(
                        obs_store.iter_between_utc(
                            kickoff - timedelta(days=CLOSING_LOOKBACK_DAYS),
                            kickoff + timedelta(days=1),
                            game_ids=[record.game.game_id],
                        )
                    )
                    closing_count += attach_closing_lines(
                        data_dir,
                        observations,
                        game_id=record.game.game_id,
                        kickoff_utc=record.game.scheduled_start_utc,
                        home_team_id=record.game.home_team_id,
                        away_team_id=record.game.away_team_id,
                        store=ledger,
                    )
                else:
                    skipped_quote_reads += 1
            except Exception as error:
                logger.warning(
                    "Failed to attach closing lines for game %s: %s",
                    record.game.game_id,
                    error,
                )

            if _has_scores(record):
                try:
                    grading_count += grade_game_bets(
                        data_dir,
                        game_id=record.game.game_id,
                        fg_home=record.home_score or 0,
                        fg_away=record.away_score or 0,
                        h1_home=None,
                        h1_away=None,
                        q1_home=None,
                        q1_away=None,
                        store=ledger,
                    )
                except Exception as error:
                    logger.warning(
                        "Failed to grade bets for game %s: %s",
                        record.game.game_id,
                        error,
                    )

    logger.info(
        "Post-game enrichment: %d games, %d closing lines attached, %d bets graded, "
        "%d games without closable records (quotes not read)",
        len(completed),
        closing_count,
        grading_count,
        skipped_quote_reads,
    )

    return {
        "closing_lines_attached": closing_count,
        "bets_graded": grading_count,
        "games_processed": len(completed),
        "games_quotes_skipped": skipped_quote_reads,
    }


def _has_scores(record: NflverseScheduleRecord) -> bool:
    """Check if game has valid scores for grading."""
    return record.home_score is not None and record.away_score is not None
