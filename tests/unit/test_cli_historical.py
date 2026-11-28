"""Tests for historical CLI backfill planning and quota estimation."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import typer

from gbsv_nfl.cli_historical import (
    SnapshotRequest,
    build_backfill_plan,
    build_kickoff_anchored_snapshots,
    snapshot_exists,
)
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.the_odds_api import ADDITIONAL_MARKET_KEYS, FEATURED_MARKET_KEYS
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore


def test_featured_markets_are_sport_level_compatible() -> None:
    """Sport-level historical endpoint only accepts h2h, spreads, totals.
    
    Team totals require per-event endpoint and force 422 errors on sport-level.
    This test ensures FEATURED_MARKET_KEYS matches the sport-level contract.
    """
    assert FEATURED_MARKET_KEYS == ("h2h", "spreads", "totals")
    assert "team_totals" not in FEATURED_MARKET_KEYS


def _record(kickoff: datetime, game_id: str) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=kickoff,
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


def test_kickoff_snapshots_dedupe_identical_timestamps() -> None:
    """Different slots whose cadence offsets land on the same instant fetch once."""
    early = datetime(2026, 9, 13, 17, 0, tzinfo=UTC)
    late = early + timedelta(hours=1)
    requests = build_kickoff_anchored_snapshots(
        [_record(early, "g1"), _record(late, "g2")], {"T-1h", "T-2h"}, "us"
    )
    keys = [r.idempotency_key for r in requests]
    assert len(keys) == len(set(keys))
    # early-1h == late-2h, so 3 unique featured snapshots instead of 4
    assert len([r for r in requests if r.markets == FEATURED_MARKET_KEYS]) == 3


def test_open_cadence_is_kept_with_period_markets() -> None:
    kickoff = datetime(2026, 9, 13, 17, 0, tzinfo=UTC)
    requests = build_kickoff_anchored_snapshots([_record(kickoff, "g1")], {"T-14d"}, "us")
    assert {r.markets for r in requests} == {FEATURED_MARKET_KEYS, ADDITIONAL_MARKET_KEYS}
    assert all(r.timestamp_utc == kickoff - timedelta(days=14) for r in requests)


def test_markets_scope_main_drops_per_event_requests(tmp_path: Path) -> None:
    kickoff = datetime(2026, 9, 13, 17, 0, tzinfo=UTC)
    fake = SimpleNamespace(records=(_record(kickoff, "g1"),))
    with patch("gbsv_nfl.cli_historical.NflverseSchedules") as schedules:
        schedules.return_value.fetch.return_value = fake
        main = build_backfill_plan((2026,), "us", RawObjectStore(tmp_path), "default", "main")
        full = build_backfill_plan((2026,), "us", RawObjectStore(tmp_path), "default", "all")
    assert main.per_event_requests == ()
    assert main.estimated_per_event_cost == 0
    assert main.sport_level_requests == full.sport_level_requests
    assert full.per_event_requests
    with pytest.raises(typer.BadParameter):
        build_backfill_plan((2026,), "us", RawObjectStore(tmp_path), "default", "bogus")


def test_snapshot_exists_uses_exact_request_ledger(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    t_1h = SnapshotRequest(datetime(2026, 9, 13, 16, 0, tzinfo=UTC), FEATURED_MARKET_KEYS, "us")
    t_10m = SnapshotRequest(
        datetime(2026, 9, 13, 16, 50, tzinfo=UTC), FEATURED_MARKET_KEYS, "us"
    )
    assert not snapshot_exists(store, t_1h)
    store.record_completed_snapshot(t_1h.idempotency_key)
    store.record_completed_snapshot(t_1h.idempotency_key)  # idempotent
    assert snapshot_exists(store, t_1h)
    # Same day, different snapshot: must still be fetched on resume.
    assert not snapshot_exists(store, t_10m)


def test_per_event_slot_requests_have_distinct_keys() -> None:
    stamp = datetime(2026, 9, 13, 16, 50, tzinfo=UTC)
    a = SnapshotRequest(stamp, ADDITIONAL_MARKET_KEYS, "us", kickoff_slot_utc=stamp)
    b = SnapshotRequest(
        stamp, ADDITIONAL_MARKET_KEYS, "us", kickoff_slot_utc=stamp + timedelta(hours=3)
    )
    assert a.idempotency_key != b.idempotency_key
