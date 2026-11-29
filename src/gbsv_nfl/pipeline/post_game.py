"""Post-game ledger enrichment: attach closing lines and grade bets.

Full-game (FG) records are graded from the nflverse schedule finals of games completed in
the lookback window. First-half (1H) and first-quarter (1Q) records are graded from the
nflverse play-by-play end-of-quarter scores, through ``evaluation.realized_outcomes`` (the
one pbp parser). pbp publishes some time after the final whistle, so every run revisits
every final game of the season that still has an ungraded 1H/1Q record; a period is graded
only once its score is present and consistent, and a missing one is reported with its
reason. A record that already carries a result is never overwritten by the period pass.
"""

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.markets import Segment
from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.evaluation.realized_outcomes import (
    OUTCOME_SOURCE,
    PBP_PROVIDER,
    PeriodBoxFetcher,
    RealizedOutcomes,
    load_realized_outcomes,
    nflverse_fetchers,
)
from gbsv_nfl.logging_redact import safe_error_text
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.tracking.closing import attach_closing_lines, closing_quotes_needed
from gbsv_nfl.tracking.grading import grade_game_bets, selection_side_recorded
from gbsv_nfl.tracking.ledger import GRADING_METHOD, BetRecord, BetRecordStore

# Season-long lines can be captured months before kickoff.
CLOSING_LOOKBACK_DAYS = 400

PERIOD_SEGMENTS: tuple[Segment, ...] = (Segment.FIRST_HALF, Segment.FIRST_QUARTER)
_PERIOD_VALUES = tuple(segment.value for segment in PERIOD_SEGMENTS)
# Per-game rows in the run summary are capped; reason counts are always complete.
MAX_REPORTED_UNGRADED = 50
REASON_GAME_NOT_SCORED = "game has no realized outcome (not final or not in schedule)"
REASON_NOT_GRADED = "score present but record was not graded (see grading log)"
REASON_GRADING_ERROR = "grading raised an error"

logger = logging.getLogger(__name__)


def enrich_completed_games(
    data_dir: Path,
    *,
    season: int,
    lookback_days: int = 7,
    grade_periods: bool = True,
    fetch_period_boxes: PeriodBoxFetcher | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Attach closing lines and grade bets for recently completed games.

    Args:
        data_dir: Data directory
        season: NFL season
        lookback_days: How many days back to check for completed games (FG grading and
            closing lines). 1H/1Q revisits cover every final game of the season.
        grade_periods: Grade 1H/1Q records from nflverse play-by-play. The season's pbp
            file is fetched at most once per call, and only when some final game still
            has an ungraded 1H/1Q record.
        fetch_period_boxes: pbp fetcher (default: the nflverse release file)
        now_utc: Aware evaluation time (default: now)

    Returns:
        Dictionary with enrichment counts; ``period_grading`` reports the 1H/1Q pass.
    """
    if now_utc is not None and now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    raw_store = RawObjectStore(data_dir)
    obs_store = create_observation_store(data_dir)

    schedule = NflverseSchedules(raw_store).fetch(season)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    cutoff = now - timedelta(days=lookback_days)

    completed = [
        record
        for record in schedule.records
        if record.game.status == GameStatus.FINAL
        and record.game.scheduled_start_utc >= cutoff
        and record.game.scheduled_start_utc <= now
    ]
    finals = [
        record
        for record in schedule.records
        if record.game.status == GameStatus.FINAL
        and _has_scores(record)
        and record.game.scheduled_start_utc <= now
    ]

    if not completed:
        logger.info("No completed games in last %d days for season %d", lookback_days, season)
        if not grade_periods or not finals:
            return {
                "closing_lines_attached": 0,
                "bets_graded": 0,
                "fg_bets_graded": 0,
                "period_bets_graded": 0,
                "games_processed": 0,
                "games_quotes_skipped": 0,
                "period_grading": _period_summary(enabled=grade_periods, season=season),
            }

    # Read only each completed game's quotes. obs_store.all() materialised the
    # whole SQL store and OOM'd the 2 GB Flex worker after training (exit 137).
    closing_count = 0
    grading_count = 0
    skipped_quote_reads = 0
    pending: dict[str, Counter[str]] = {}
    period = _period_summary(enabled=grade_periods, season=season)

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
                        segments=(Segment.FULL_GAME,),
                    )
                except Exception as error:
                    logger.warning(
                        "Failed to grade bets for game %s: %s",
                        record.game.game_id,
                        error,
                    )

        if grade_periods:
            # Inside the batch the ledger reads are local; an error here must not
            # abort the batch (that would drop the FG updates above).
            try:
                pending = _find_pending_period_records(ledger, finals, period)
            except Exception as error:
                period["error"] = f"pending scan: {safe_error_text(error)}"
                logger.warning("Period grading scan failed: %s", safe_error_text(error))

    # The pbp fetch and the period grading run after the FG batch has been written, so
    # a pbp failure (or a slow download) can never cost the FG grades or hold the lock.
    period_count = 0
    if grade_periods and pending:
        try:
            period_count = _grade_pending_periods(
                data_dir,
                ledger=ledger,
                season=season,
                schedule_records=schedule.records,
                pending=pending,
                fetch_period_boxes=fetch_period_boxes or nflverse_fetchers(data_dir)[1],
                graded_at_utc=now,
                summary=period,
            )
        except Exception as error:
            period["error"] = f"period grading: {safe_error_text(error)}"
            logger.warning("Period grading failed: %s", safe_error_text(error))

    logger.info(
        "Post-game enrichment: %d games, %d closing lines attached, %d FG bets graded, "
        "%d 1H/1Q bets graded, %d games without closable records (quotes not read)",
        len(completed),
        closing_count,
        grading_count,
        period_count,
        skipped_quote_reads,
    )
    if grade_periods:
        logger.info("POST_GAME_PERIOD_GRADING: %s", period)

    return {
        "closing_lines_attached": closing_count,
        "bets_graded": grading_count + period_count,
        "fg_bets_graded": grading_count,
        "period_bets_graded": period_count,
        "games_processed": len(completed),
        "games_quotes_skipped": skipped_quote_reads,
        "period_grading": period,
    }


def _period_summary(*, enabled: bool, season: int) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "season": season,
        "source": OUTCOME_SOURCE,
        "games_with_pending_records": 0,
        "pending_records": dict.fromkeys(_PERIOD_VALUES, 0),
        "records_side_unrecorded": 0,
        "records_with_prior_result_untouched": 0,
        "pbp_fetch": {"status": "not_needed"},
        "bets_graded": dict.fromkeys(_PERIOD_VALUES, 0),
        "games_graded": 0,
        "ungraded_records": dict.fromkeys(_PERIOD_VALUES, 0),
        "ungraded_reasons": {value: {} for value in _PERIOD_VALUES},
        "ungraded_games": [],
        "ungraded_games_truncated": False,
    }


def _pending_segments(
    records: tuple[BetRecord, ...], summary: dict[str, Any]
) -> Counter[str]:
    """Count a game's 1H/1Q records still waiting for a first result."""
    pending: Counter[str] = Counter()
    for record in records:
        if record.segment not in _PERIOD_VALUES:
            continue
        if record.result is not None:
            # Graded already (by this rule, or a legacy result): never overwritten here.
            if record.grading_method != GRADING_METHOD:
                summary["records_with_prior_result_untouched"] += 1
            continue
        if not selection_side_recorded(record):
            # Can never be graded; it must not keep a pbp fetch alive.
            summary["records_side_unrecorded"] += 1
            continue
        pending[record.segment] += 1
    return pending


def _find_pending_period_records(
    ledger: BetRecordStore,
    finals: list[NflverseScheduleRecord],
    summary: dict[str, Any],
) -> dict[str, Counter[str]]:
    pending: dict[str, Counter[str]] = {}
    for game_id in dict.fromkeys(record.game.game_id for record in finals):
        counts = _pending_segments(ledger.for_game(game_id), summary)
        if counts:
            pending[game_id] = counts
    summary["games_with_pending_records"] = len(pending)
    summary["pending_records"] = {
        value: sum(counts[value] for counts in pending.values()) for value in _PERIOD_VALUES
    }
    return pending


def _grade_pending_periods(
    data_dir: Path,
    *,
    ledger: BetRecordStore,
    season: int,
    schedule_records: Sequence[NflverseScheduleRecord],
    pending: Mapping[str, Counter[str]],
    fetch_period_boxes: PeriodBoxFetcher,
    graded_at_utc: datetime,
    summary: dict[str, Any],
) -> int:
    """Fetch the season's pbp once and grade every pending period that has a score."""
    # The schedule is the one already fetched for FG grading: no second download, and
    # the FG score stored on a period record is the same one its FG record was graded on.
    realized = load_realized_outcomes(
        [season],
        fetch_schedule=lambda _season: schedule_records,
        fetch_period_boxes=fetch_period_boxes,
    )
    failed = any(error.get("provider") == PBP_PROVIDER for error in realized.source_errors)
    summary["pbp_fetch"] = {
        "status": "failed" if failed else "ok",
        "errors": [dict(error) for error in realized.source_errors],
        "raw_payload_refs": list(realized.raw_payload_refs),
        "segment_available": dict(realized.segment_available),
    }

    plan: dict[str, list[Segment]] = {}
    ungraded: list[tuple[str, str, str, int]] = []
    for game_id, counts in pending.items():
        outcome = realized.outcomes.get(game_id)
        for segment in PERIOD_SEGMENTS:
            waiting = counts.get(segment.value, 0)
            if not waiting:
                continue
            home, away = (None, None) if outcome is None else outcome.scores(segment)
            if outcome is None or outcome.fg_home is None or home is None or away is None:
                ungraded.append(
                    (game_id, segment.value, _missing_reason(realized, game_id, segment), waiting)
                )
            else:
                plan.setdefault(game_id, []).append(segment)

    graded_total = 0
    if plan:
        with ledger.batch():
            for game_id, segments in plan.items():
                outcome = realized.outcomes[game_id]
                fg_home, fg_away = outcome.fg_home, outcome.fg_away
                if fg_home is None or fg_away is None:  # never planned without FG scores
                    continue
                game_graded = 0
                for segment in segments:
                    waiting = pending[game_id][segment.value]
                    home, away = outcome.scores(segment)
                    try:
                        count = grade_game_bets(
                            data_dir,
                            game_id=game_id,
                            fg_home=fg_home,
                            fg_away=fg_away,
                            h1_home=home if segment is Segment.FIRST_HALF else None,
                            h1_away=away if segment is Segment.FIRST_HALF else None,
                            q1_home=home if segment is Segment.FIRST_QUARTER else None,
                            q1_away=away if segment is Segment.FIRST_QUARTER else None,
                            graded_at_utc=graded_at_utc,
                            store=ledger,
                            segments=(segment,),
                            regrade_legacy=False,
                        )
                    except Exception as error:
                        logger.warning(
                            "Failed to grade %s bets for game %s: %s",
                            segment.value,
                            game_id,
                            safe_error_text(error),
                        )
                        ungraded.append((game_id, segment.value, REASON_GRADING_ERROR, waiting))
                        continue
                    summary["bets_graded"][segment.value] += count
                    game_graded += count
                    if count < waiting:
                        ungraded.append(
                            (game_id, segment.value, REASON_NOT_GRADED, waiting - count)
                        )
                if game_graded:
                    summary["games_graded"] += 1
                graded_total += game_graded

    reasons: dict[str, Counter[str]] = {value: Counter() for value in _PERIOD_VALUES}
    for _game_id, segment_value, reason, waiting in ungraded:
        reasons[segment_value][reason] += 1
        summary["ungraded_records"][segment_value] += waiting
    summary["ungraded_reasons"] = {
        value: dict(sorted(counter.items())) for value, counter in reasons.items()
    }
    ungraded.sort()
    summary["ungraded_games"] = [
        {"game_id": game_id, "segment": segment_value, "reason": reason, "records": waiting}
        for game_id, segment_value, reason, waiting in ungraded[:MAX_REPORTED_UNGRADED]
    ]
    summary["ungraded_games_truncated"] = len(ungraded) > MAX_REPORTED_UNGRADED
    return graded_total


def _missing_reason(realized: RealizedOutcomes, game_id: str, segment: Segment) -> str:
    reason = realized.missing_reasons_by_game.get(game_id, {}).get(segment.value)
    return reason if reason is not None else REASON_GAME_NOT_SCORED


def _has_scores(record: NflverseScheduleRecord) -> bool:
    """Check if game has valid scores for grading."""
    return record.home_score is not None and record.away_score is not None
