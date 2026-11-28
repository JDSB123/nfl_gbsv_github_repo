"""Scheduled odds ingestion with configurable cadence and quota budgeting."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from gbsv_nfl.ingestion.odds_snapshot import (
    OddsSnapshotMultiIngestion,
    capture_featured_slate_odds,
    capture_next_odds_snapshots,
    capture_next_odds_snapshots_enhanced,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.providers.the_odds_api import TACKLE_EXTRA_BOOKMAKERS, TheOddsApi
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ScheduledIngestionConfig:
    """Declarative, budgetable scheduled ingestion configuration."""

    enabled: bool
    regions: str
    opening_kickoff_minus_hours: int
    daily_kickoff_minus_hours: int
    daily_from_hours: int
    frequent_kickoff_minus_hours: int
    frequent_from_hours: int
    frequent_interval_minutes: int
    closing_kickoff_minus_minutes: int
    max_events_per_run: int

    @classmethod
    def from_settings(cls, settings: Settings) -> ScheduledIngestionConfig:
        """Build config from app settings with defaults aligned to quota headroom."""
        return cls(
            enabled=settings.scheduled_odds_ingestion_enabled,
            regions=settings.the_odds_api_regions,
            opening_kickoff_minus_hours=settings.scheduled_odds_opening_offset_hours,
            daily_kickoff_minus_hours=settings.scheduled_odds_daily_offset_hours,
            daily_from_hours=settings.scheduled_odds_daily_from_hours,
            frequent_kickoff_minus_hours=settings.scheduled_odds_frequent_offset_hours,
            frequent_from_hours=settings.scheduled_odds_frequent_from_hours,
            frequent_interval_minutes=settings.scheduled_odds_frequent_interval_minutes,
            closing_kickoff_minus_minutes=settings.scheduled_odds_closing_offset_minutes,
            max_events_per_run=settings.scheduled_odds_max_events_per_run,
        )


@dataclass(frozen=True, slots=True)
class ScheduledIngestionResult:
    """Result of one scheduled ingestion run with idempotency provenance."""

    run_at_utc: datetime
    config_snapshot: ScheduledIngestionConfig
    season: int
    schedule_record_count: int
    upcoming_event_count: int
    captured: OddsSnapshotMultiIngestion | None
    skipped_reason: str | None
    quota_budget_remaining: int | None


def should_capture_now(
    config: ScheduledIngestionConfig,
    now_utc: datetime,
    upcoming_games: Sequence[NflverseScheduleRecord],
) -> tuple[bool, str | None]:
    """Determine if odds should be captured now based on configured cadence.

    Returns (should_capture, skip_reason). Never fabricates quotes; returns False
    with an explicit reason when outside configured windows or no games qualify.
    """
    if not config.enabled:
        return False, "scheduled_odds_ingestion_enabled is False"

    upcoming = [record for record in upcoming_games if record.game.scheduled_start_utc > now_utc]
    if not upcoming:
        return False, "no upcoming games in schedule"

    next_kickoff = min(record.game.scheduled_start_utc for record in upcoming)
    hours_until_kickoff = (next_kickoff - now_utc).total_seconds() / 3600

    # Opening line: once when a game enters the configured opening window
    opening_start = config.opening_kickoff_minus_hours
    opening_end = config.opening_kickoff_minus_hours - 24
    if opening_end <= hours_until_kickoff <= opening_start:
        return True, None

    # Daily cadence: once per 24h within the configured daily window
    daily_start = config.daily_kickoff_minus_hours
    daily_end = config.daily_from_hours
    if daily_end <= hours_until_kickoff <= daily_start:
        return True, None

    # Frequent cadence: every N minutes within the configured frequent window
    frequent_start = config.frequent_kickoff_minus_hours
    frequent_end = config.frequent_from_hours
    if frequent_end <= hours_until_kickoff <= frequent_start:
        return True, None

    # Closing snapshot: once within the configured closing window before kickoff
    closing_minutes = config.closing_kickoff_minus_minutes
    minutes_until_kickoff = (next_kickoff - now_utc).total_seconds() / 60
    if 0 < minutes_until_kickoff <= closing_minutes:
        return True, None

    return False, f"no configured window matches hours_until_kickoff={hours_until_kickoff:.1f}"


# Minutes-before-kickoff checkpoints, aligned to the 15-minute model timer (each
# (lo, hi] window is hit exactly once per game by a :00/:15/:30/:45 timer).
PREGAME_ODDS_CHECKPOINTS: tuple[tuple[str, int, int], ...] = (
    ("t_minus_6h", 345, 360),
    ("t_minus_90m", 75, 90),
    ("closing", 15, 30),
)


def pregame_odds_checkpoint(now_utc: datetime, records: Any) -> str | None:
    """Return a reason string if any game is at a pregame odds checkpoint, else None."""
    hits = []
    for record in records:
        minutes = (record.game.scheduled_start_utc - now_utc).total_seconds() / 60
        for name, lo, hi in PREGAME_ODDS_CHECKPOINTS:
            if lo < minutes <= hi:
                hits.append(f"{name}:{record.game.game_id}")
    return ",".join(sorted(hits)) if hits else None


def run_scheduled_ingestion(
    settings: Settings,
    season: int,
    *,
    now_utc: datetime | None = None,
    force_reason: str | None = None,
) -> ScheduledIngestionResult:
    """Execute one scheduled ingestion run with idempotent quota budgeting.

    Captures odds for upcoming games only when configured cadence rules match.
    All skips are recorded explicitly; nothing is silently dropped.
    """
    config = ScheduledIngestionConfig.from_settings(settings)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    schedule = NflverseSchedules(raw_store).fetch(season)

    if force_reason is not None:
        # Pregame checkpoint (T-6h / T-90min / close): capture regardless of cadence windows.
        should_capture, skip_reason = (
            config.enabled,
            (None if config.enabled else "scheduled odds ingestion disabled"),
        )
    else:
        should_capture, skip_reason = should_capture_now(config, now, schedule.records)
    if not should_capture:
        return ScheduledIngestionResult(
            run_at_utc=now,
            config_snapshot=config,
            season=season,
            schedule_record_count=len(schedule.records),
            upcoming_event_count=sum(
                1 for r in schedule.records if r.game.scheduled_start_utc > now
            ),
            captured=None,
            skipped_reason=skip_reason,
            quota_budget_remaining=None,
        )

    if not settings.the_odds_api_key:
        return ScheduledIngestionResult(
            run_at_utc=now,
            config_snapshot=config,
            season=season,
            schedule_record_count=len(schedule.records),
            upcoming_event_count=sum(
                1 for r in schedule.records if r.game.scheduled_start_utc > now
            ),
            captured=None,
            skipped_reason="THE_ODDS_API_KEY is not configured",
            quota_budget_remaining=None,
        )

    adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)

    # Use enhanced capture if any enhanced features are enabled
    use_enhanced = (
        settings.odds_capture_enable_alternates
        or settings.odds_capture_enable_sharp_batch
        or settings.odds_capture_enable_exchange_batch
        or settings.odds_capture_enable_player_props
    )

    if use_enhanced:
        capture_player_props = settings.odds_capture_enable_player_props and (
            force_reason is not None
            or _in_props_t24_window(schedule.records, now)
            or _in_props_t6_window(schedule.records, now)
            or _in_close_window(schedule.records, now)
        )
        captured = capture_next_odds_snapshots_enhanced(
            adapter,
            schedule.records,
            create_observation_store(settings.gbsv_nfl_data_dir, settings=settings),
            region=config.regions,
            max_events=config.max_events_per_run,
            now_utc=now,
            enable_alternates=settings.odds_capture_enable_alternates,
            enable_sharp_batch=settings.odds_capture_enable_sharp_batch,
            enable_exchange_batch=settings.odds_capture_enable_exchange_batch,
            enable_player_props=capture_player_props,
            props_sink=_rec_yds_props_sink() if capture_player_props else None,
            tackle_extra_bookmakers=(
                TACKLE_EXTRA_BOOKMAKERS
                if capture_player_props and settings.odds_capture_tackle_extra_books
                else ()
            ),
        )
    else:
        captured = capture_next_odds_snapshots(
            adapter,
            schedule.records,
            create_observation_store(settings.gbsv_nfl_data_dir, settings=settings),
            region=config.regions,
            max_events=config.max_events_per_run,
            now_utc=now,
        )

    # Detail capture covers only the nearest ``max_events`` kickoffs; refresh FG quotes for
    # every other listed game (future weeks) with one sport-wide request so the board never
    # serves months-old prints when fresher quotes are a single call away. Best effort.
    try:
        featured = capture_featured_slate_odds(
            adapter,
            schedule.records,
            create_observation_store(settings.gbsv_nfl_data_dir, settings=settings),
            region=config.regions,
            now_utc=now,
            exclude_game_ids=frozenset(item.game_id for item in captured.captured),
        )
        logger.info("FEATURED_SLATE_CAPTURE: %s", featured.as_dict())
    except Exception as error:
        logger.warning("FEATURED_SLATE_CAPTURE failed: %s: %s", type(error).__name__, error)

    # Extract remaining quota if available from the last response
    quota_remaining: int | None = None
    if captured.quota_header_names and "x-requests-remaining" in captured.quota_header_names:
        # The quota value is not returned by the result; would need to be extracted
        # from adapter internal state or response. For now, mark as monitored.
        pass

    if (
        (
            force_reason is not None
            or _in_props_t24_window(schedule.records, now)
            or _in_props_t6_window(schedule.records, now)
            or _in_close_window(schedule.records, now)
        )
        and settings.betsapi_props_capture_enabled
        and settings.betsapi_token
    ):
        from gbsv_nfl.ingestion.betsapi_props import capture_bet365_props
        from gbsv_nfl.props.bet365_quotes import quotes_sink
        from gbsv_nfl.props.bet365_tackles import shadow_sink

        try:
            capture_bet365_props(
                settings.betsapi_token.get_secret_value(),
                raw_store,
                now_utc=now,
                max_events=settings.betsapi_props_max_events,
                sink=_fan_out(shadow_sink(schedule.records), quotes_sink(schedule.records)),
            )
        except Exception as error:  # research capture must never break odds
            logger.warning("bet365 props capture failed: %s", type(error).__name__)

    return ScheduledIngestionResult(
        run_at_utc=now,
        config_snapshot=config,
        season=season,
        schedule_record_count=len(schedule.records),
        upcoming_event_count=captured.candidate_event_count,
        captured=captured,
        skipped_reason=None,
        quota_budget_remaining=quota_remaining,
    )


def _rec_yds_props_sink() -> Any:
    """Props side-channel: fan the T-24h/close props payload out to every prop layer."""
    import logging

    from gbsv_nfl.props.rec_yds_over import record_quotes_sink
    from gbsv_nfl.props.solo_tackles_under import record_quotes_sink as tackles_sink
    from gbsv_nfl.props.tackles_assists_under import record_quotes_sink as ta_sink

    sinks = (record_quotes_sink(), tackles_sink(), ta_sink())

    def sink(record: Any, payload: Any, now: Any) -> None:
        for each in sinks:
            try:
                each(record, payload, now)
            except Exception:  # one prop layer must not block another
                logging.getLogger(__name__).warning("props sink failed", exc_info=True)

    return sink


def _in_props_t24_window(records: Sequence[NflverseScheduleRecord], now: datetime) -> bool:
    """True when any game kicks off 22-26h from now (T-24h prop pricing snapshot)."""
    for record in records:
        hours = (record.game.scheduled_start_utc - now).total_seconds() / 3600
        if 22 <= hours <= 26:
            return True
    return False


# T-6h tackle fallback snapshot window (matches props.solo_tackles_under.T6_WINDOW_HOURS).
PROPS_T6_WINDOW_HOURS = (5.5, 6.5)


def _in_props_t6_window(records: Sequence[NflverseScheduleRecord], now: datetime) -> bool:
    """True when any game kicks off 5.5-6.5h from now (T-6h prop fallback snapshot).

    The hourly pull fires at :00, the same instant as the model timer's forced T-6h
    capture for :00 kickoffs; whichever wins the store lock must fetch props.
    """
    lo, hi = PROPS_T6_WINDOW_HOURS
    for record in records:
        hours = (record.game.scheduled_start_utc - now).total_seconds() / 3600
        if lo <= hours <= hi:
            return True
    return False


def estimate_monthly_quota_usage(config: ScheduledIngestionConfig) -> dict[str, Any]:
    """Estimate monthly quota usage for a typical NFL regular-season schedule.

    Conservative assumptions:
    - 16 games/week (typical regular season)
    - 18 weeks
    - Each capture calls: 1 list_events (free) + 1 sport_odds + detail for top N
    - sport_odds cost: ~3 markets * regions
    - event detail: ~12 markets * regions per event
    """
    region_count = len([r.strip() for r in config.regions.split(",") if r.strip()])
    games_per_week = 16
    weeks = 18

    # Opening: 1x per game when entering window
    opening_runs = games_per_week * weeks
    opening_sport_odds_cost = 3 * region_count  # FG featured markets
    opening_detail_cost = config.max_events_per_run * 12 * region_count
    opening_total = opening_runs * (opening_sport_odds_cost + opening_detail_cost)

    # Daily: assume 1/day for 6 days before each Sunday (6 runs/week)
    daily_runs = 6 * weeks
    daily_sport_odds_cost = 3 * region_count
    daily_detail_cost = config.max_events_per_run * 12 * region_count
    daily_total = daily_runs * (daily_sport_odds_cost + daily_detail_cost)

    # Frequent: assume every N minutes for 24h before kickoff
    frequent_hours = config.frequent_kickoff_minus_hours - config.frequent_from_hours
    frequent_runs_per_game = (frequent_hours * 60) / config.frequent_interval_minutes
    frequent_runs = int(frequent_runs_per_game * games_per_week * weeks)
    frequent_sport_odds_cost = 3 * region_count
    frequent_detail_cost = config.max_events_per_run * 12 * region_count
    frequent_total = frequent_runs * (frequent_sport_odds_cost + frequent_detail_cost)

    # Closing: 1x per game
    closing_runs = games_per_week * weeks
    closing_sport_odds_cost = 3 * region_count
    closing_detail_cost = config.max_events_per_run * 12 * region_count
    closing_total = closing_runs * (closing_sport_odds_cost + closing_detail_cost)

    total_monthly = opening_total + daily_total + frequent_total + closing_total

    return {
        "region_count": region_count,
        "regions": config.regions,
        "max_events_per_run": config.max_events_per_run,
        "opening": {
            "runs": opening_runs,
            "cost_per_run": opening_sport_odds_cost + opening_detail_cost,
            "monthly_total": opening_total,
        },
        "daily": {
            "runs": daily_runs,
            "cost_per_run": daily_sport_odds_cost + daily_detail_cost,
            "monthly_total": daily_total,
        },
        "frequent": {
            "runs": frequent_runs,
            "cost_per_run": frequent_sport_odds_cost + frequent_detail_cost,
            "monthly_total": frequent_total,
            "interval_minutes": config.frequent_interval_minutes,
        },
        "closing": {
            "runs": closing_runs,
            "cost_per_run": closing_sport_odds_cost + closing_detail_cost,
            "monthly_total": closing_total,
        },
        "estimated_monthly_total": total_monthly,
        "note": "Conservative estimate; actual cost depends on provider response content",
    }


def _in_close_window(records: Sequence[NflverseScheduleRecord], now: datetime) -> bool:
    """True within 3h of kickoff for both Odds API and bet365 closing prop captures."""
    return any(
        0 < (r.game.scheduled_start_utc - now).total_seconds() / 3600 <= 3.0 for r in records
    )


def _fan_out(*sinks: Any) -> Any:
    """One BetsAPI callback that feeds every sink; a failing sink never blocks the others."""
    import logging

    def sink(event: Any, prematch: Any, now: Any) -> None:
        for each in sinks:
            try:
                each(event, prematch, now)
            except Exception:
                logging.getLogger(__name__).warning("bet365 sink failed", exc_info=True)

    return sink
