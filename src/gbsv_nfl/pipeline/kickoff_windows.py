"""Kickoff window detection and scheduling for model pipeline runs."""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)

# Window before kickoff to trigger pipeline (90 minutes)
KICKOFF_LEAD_TIME_MINUTES = 90
# Lean board refresh starts earlier so latest.json is not stale all afternoon
PREGAME_BOARD_LEAD_TIME_MINUTES = 360

# Daily pipeline window: run before each NFL game day
# Thu=3, Sat=5, Sun=6, Mon=0 at 3 AM UTC (covers Thu/Sat/Sun/Mon games)
DAILY_PIPELINE_HOUR_UTC = 3
DAILY_PIPELINE_WEEKDAYS = {0, 3, 5, 6}  # Monday=0, Thursday=3, Saturday=5, Sunday=6


@dataclass(frozen=True)
class KickoffWindow:
    """A kickoff window that should trigger the model pipeline."""
    
    season: int
    window_key: str  # Unique idempotency key for this window
    kickoff_utc: datetime
    game_ids: list[str]
    window_type: str  # "kickoff" or "daily"


def round_to_window(dt: datetime, window_minutes: int = 30) -> datetime:
    """Round datetime to nearest window boundary for idempotency."""
    minutes = (dt.minute // window_minutes) * window_minutes
    return dt.replace(minute=minutes, second=0, microsecond=0)


def detect_upcoming_kickoff_windows(
    now_utc: datetime,
    season: int,
    raw_store: RawObjectStore,
    lead_time_minutes: int = KICKOFF_LEAD_TIME_MINUTES,
) -> list[KickoffWindow]:
    """Detect upcoming kickoff windows that should trigger the model pipeline.
    
    Identifies games with kickoffs within the lead time window (default 90 minutes)
    from now. Groups games by rounded kickoff time to create stable idempotency keys.
    
    Args:
        now_utc: Current UTC time
        season: NFL season to check
        raw_store: Raw object store for fetching schedule
        lead_time_minutes: Minutes before kickoff to trigger (default 90)
        
    Returns:
        List of kickoff windows requiring pipeline execution
    """
    try:
        schedule = NflverseSchedules(raw_store).fetch(season)
    except Exception as error:
        logger.exception("Failed to fetch schedule for season %d: %s", season, error)
        return []
    
    lead_time = timedelta(minutes=lead_time_minutes)
    window_start = now_utc
    window_end = now_utc + lead_time
    
    # Find all scheduled games with kickoffs in the window
    upcoming: dict[str, list[NflverseScheduleRecord]] = {}
    
    for record in schedule.records:
        kickoff = record.game.scheduled_start_utc
        
        # Skip games outside the window
        if kickoff < window_start or kickoff > window_end:
            continue
        
        # Skip games already started/completed
        if kickoff <= now_utc:
            continue
        
        # Round kickoff to create stable window key
        rounded = round_to_window(kickoff, window_minutes=30)
        window_key = rounded.strftime("%Y-%m-%d-%H%M")
        
        if window_key not in upcoming:
            upcoming[window_key] = []
        
        upcoming[window_key].append(record)
    
    # Create window objects
    windows: list[KickoffWindow] = []
    
    for window_key, records in upcoming.items():
        kickoffs = [r.game.scheduled_start_utc for r in records]
        earliest_kickoff = min(kickoffs)
        game_ids = [r.game.game_id for r in records]
        
        windows.append(
            KickoffWindow(
                season=season,
                window_key=f"kickoff:{season}:{window_key}",
                kickoff_utc=earliest_kickoff,
                game_ids=game_ids,
                window_type="kickoff",
            )
        )
    
    return windows


def is_daily_pipeline_window(now_utc: datetime) -> bool:
    """Check if current time is within the daily pipeline window.
    
    Daily pipeline runs on Monday, Thursday, Saturday, Sunday at 3 AM UTC (±30 min window).
    This ensures fresh models before Thu/Sat/Sun/Mon games.
    
    Args:
        now_utc: Current UTC time
        
    Returns:
        True if within daily window
    """
    weekday = now_utc.weekday()
    hour = now_utc.hour
    minute = now_utc.minute
    
    # Check if it's the right day
    if weekday not in DAILY_PIPELINE_WEEKDAYS:
        return False
    
    # Check if within ±30 min of 3 AM
    target_minutes = DAILY_PIPELINE_HOUR_UTC * 60
    current_minutes = hour * 60 + minute
    
    return abs(current_minutes - target_minutes) <= 30


def get_daily_pipeline_window(now_utc: datetime, season: int) -> KickoffWindow | None:
    """Get daily pipeline window if current time is within it.
    
    Args:
        now_utc: Current UTC time
        season: NFL season
        
    Returns:
        KickoffWindow for daily run or None
    """
    if not is_daily_pipeline_window(now_utc):
        return None
    
    date_key = now_utc.strftime("%Y-%m-%d")
    
    return KickoffWindow(
        season=season,
        window_key=f"daily:{season}:{date_key}",
        kickoff_utc=now_utc.replace(
            hour=DAILY_PIPELINE_HOUR_UTC, minute=0, second=0, microsecond=0
        ),
        game_ids=[],
        window_type="daily",
    )


def get_current_nfl_season() -> int:
    """Get current NFL season based on current date.
    
    NFL season starts in September and runs through February.
    Games in Jan/Feb are part of the previous calendar year's season.
    
    Returns:
        Current NFL season year
    """
    now = datetime.now(UTC)
    year = now.year
    month = now.month
    
    # Jan/Feb games are part of previous season
    if month <= 2:
        return year - 1
    
    # Sep-Dec games are part of current season
    if month >= 9:
        return year
    
    # Mar-Aug: offseason, use previous season
    return year - 1
