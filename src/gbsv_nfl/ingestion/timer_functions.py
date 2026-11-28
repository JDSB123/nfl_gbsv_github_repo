"""Azure Functions timer-triggered orchestration for scheduled ingestion."""

import logging
from datetime import UTC, datetime
from typing import Any

from gbsv_nfl.ingestion.scheduled_odds import (
    ScheduledIngestionConfig,
    estimate_monthly_quota_usage,
    run_scheduled_ingestion,
)
from gbsv_nfl.settings import Settings

logger = logging.getLogger(__name__)


def odds_timer_handler(
    settings: Settings | None = None, *, force_reason: str | None = None
) -> dict[str, Any]:
    """Timer-triggered odds ingestion handler for Azure Functions.

    Returns a JSON-serializable dict suitable for logging and monitoring.
    Idempotent: multiple calls in the same minute produce identical captures.
    """
    settings = settings or Settings()
    now = datetime.now(UTC)
    season = now.year if now.month >= 8 else now.year - 1

    logger.info(
        "Scheduled odds ingestion triggered at %s for season %d",
        now.isoformat(),
        season,
    )

    result = run_scheduled_ingestion(settings, season, now_utc=now, force_reason=force_reason)

    if result.captured:
        logger.info(
            "Captured %d events (%d inserted, %d duplicates) with regions=%s",
            len(result.captured.captured),
            result.captured.inserted_count,
            result.captured.duplicate_count,
            result.config_snapshot.regions,
        )
    elif result.skipped_reason:
        logger.info("Scheduled ingestion skipped: %s", result.skipped_reason)

    return {
        "run_at_utc": result.run_at_utc.isoformat(),
        "season": result.season,
        "enabled": result.config_snapshot.enabled,
        "regions": result.config_snapshot.regions,
        "schedule_record_count": result.schedule_record_count,
        "upcoming_event_count": result.upcoming_event_count,
        "captured": result.captured.as_dict() if result.captured else None,
        "skipped_reason": result.skipped_reason,
    }


def estimate_quota_command(settings: Settings | None = None) -> dict[str, Any]:
    """CLI/HTTP handler to estimate monthly scheduled ingestion quota usage."""
    settings = settings or Settings()
    config = ScheduledIngestionConfig.from_settings(settings)
    return estimate_monthly_quota_usage(config)
