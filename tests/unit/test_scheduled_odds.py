"""Unit tests for scheduled odds ingestion."""

from datetime import UTC, datetime

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
from gbsv_nfl.ingestion.scheduled_odds import (
    ScheduledIngestionConfig,
    estimate_monthly_quota_usage,
    should_capture_now,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def _make_schedule_record(kickoff_utc: datetime) -> NflverseScheduleRecord:
    """Helper to create a minimal schedule record for testing."""
    return NflverseScheduleRecord(
        game=CanonicalGame(
            game_id="test",
            season=2026,
            season_type="REG",
            week=1,
            scheduled_start_utc=kickoff_utc,
            home_team_id="KC",
            away_team_id="SF",
            venue_id="test",
            status=GameStatus.SCHEDULED,
            created_at_utc=datetime.now(UTC),
            updated_at_utc=datetime.now(UTC),
        ),
        venue_observation=VenueRoofObservation(
            venue_id="test",
            source="test",
            source_venue_id="test",
            source_venue_name="Test Stadium",
            roof=RoofType.OUTDOORS,
            observed_for_game_id="test",
            observed_at_utc=datetime.now(UTC),
        ),
        is_neutral_site=False,
        provider_mapping=ProviderEventMapping(
            game_id="test",
            provider="test",
            provider_event_id="test",
            first_seen_at_utc=datetime.now(UTC),
            last_seen_at_utc=datetime.now(UTC),
            method="manual",
            confidence=1.0,
        ),
        source_gameday="2026-01-01",
        source_gametime="18:00",
        source_timezone="America/New_York",
        home_rest=7,
        away_rest=7,
        div_game=False,
        surface="grass",
        home_score=None,
        away_score=None,
        home_moneyline=None,
        away_moneyline=None,
        spread_line=None,
        total_line=None,
        source_row_sha256="test",
        raw_payload_ref="test",
        source_quality_flags=(),
    )


def test_should_capture_disabled() -> None:
    """Disabled ingestion always returns False."""
    config = ScheduledIngestionConfig(
        enabled=False,
        regions="us",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    should_capture, reason = should_capture_now(
        config, datetime.now(UTC), []
    )
    assert not should_capture
    assert reason and ("disabled" in reason or "False" in reason)


def test_should_capture_no_upcoming_games() -> None:
    """No upcoming games means no capture."""
    config = ScheduledIngestionConfig(
        enabled=True,
        regions="us",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    should_capture, reason = should_capture_now(
        config, datetime.now(UTC), []
    )
    assert not should_capture
    assert reason and "no upcoming games" in reason


def test_should_capture_opening_window() -> None:
    """Game 6 days away (in opening window) should trigger capture."""
    config = ScheduledIngestionConfig(
        enabled=True,
        regions="us",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    kickoff = datetime(2026, 1, 7, 18, 0, tzinfo=UTC)  # 6 days away
    game = _make_schedule_record(kickoff)
    
    should_capture, _reason = should_capture_now(config, now, [game])
    assert should_capture
    # _reason is None when capture is True (no skip reason needed)


def test_should_capture_closing_window() -> None:
    """Game 30 min away (in closing window) should trigger capture."""
    config = ScheduledIngestionConfig(
        enabled=True,
        regions="us",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    now = datetime(2026, 1, 1, 17, 30, tzinfo=UTC)
    kickoff = datetime(2026, 1, 1, 18, 0, tzinfo=UTC)  # 30 min away
    game = _make_schedule_record(kickoff)
    
    should_capture, _reason = should_capture_now(config, now, [game])
    assert should_capture
    # _reason is None when capture is True (no skip reason needed)


def test_should_capture_outside_windows() -> None:
    """Game 10 hours away (not in any window) should not trigger capture."""
    config = ScheduledIngestionConfig(
        enabled=True,
        regions="us",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    now = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    kickoff = datetime(2026, 1, 9, 18, 0, tzinfo=UTC)  # 8 days + 10 hours (> 168h opening)
    game = _make_schedule_record(kickoff)
    
    should_capture, reason = should_capture_now(config, now, [game])
    assert not should_capture
    assert reason  # Should have a skip reason when capture is False


def test_estimate_monthly_quota_single_region() -> None:
    """Single region quota estimate should match expected order of magnitude."""
    config = ScheduledIngestionConfig(
        enabled=True,
        regions="us",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    estimate = estimate_monthly_quota_usage(config)
    
    assert estimate["region_count"] == 1
    assert estimate["estimated_monthly_total"] > 0
    assert estimate["estimated_monthly_total"] < 10_000_000  # Reasonable upper bound


def test_estimate_monthly_quota_multi_region() -> None:
    """Multi-region (us,eu) quota should be ~2x single region."""
    config_single = ScheduledIngestionConfig(
        enabled=True,
        regions="us",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    config_multi = ScheduledIngestionConfig(
        enabled=True,
        regions="us,eu",
        max_events_per_run=10,
        opening_kickoff_minus_hours=168,
        daily_kickoff_minus_hours=144,
        daily_from_hours=48,
        frequent_kickoff_minus_hours=48,
        frequent_from_hours=1,
        frequent_interval_minutes=15,
        closing_kickoff_minus_minutes=60,
    )
    
    estimate_single = estimate_monthly_quota_usage(config_single)
    estimate_multi = estimate_monthly_quota_usage(config_multi)
    
    assert estimate_multi["region_count"] == 2
    assert estimate_multi["estimated_monthly_total"] > estimate_single["estimated_monthly_total"]
    ratio = estimate_multi["estimated_monthly_total"] / estimate_single["estimated_monthly_total"]
    assert 1.8 < ratio < 2.2  # Should be close to 2x
