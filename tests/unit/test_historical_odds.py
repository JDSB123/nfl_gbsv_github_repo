from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx
import respx

from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.ingestion.odds_historical import (
    default_historical_as_of_times,
    ingest_historical_featured_snapshot,
    ingest_historical_period_snapshot,
    remaining_quota,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.the_odds_api import BASE_URL, NFL_SPORT_KEY, TheOddsApi
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore


def _schedule_record() -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 0, 15, tzinfo=UTC),
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


@respx.mock
def test_historical_probe_entitled(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2025-12-07T17:00:00Z",
                "data": [{"id": "event-1", "home_team": "Seattle Seahawks"}],
            },
            headers={"x-requests-remaining": "900", "x-requests-used": "10"},
        )
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    result = adapter.probe_historical_entitlement(datetime(2025, 12, 7, 17, tzinfo=UTC))
    assert result["entitlement"] == "ENTITLED"
    assert result["status_code"] == 200
    assert result["event_count"] == 1
    assert "x-requests-remaining" in result["quota_headers_present"]


@respx.mock
def test_historical_probe_not_entitled(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(401, json={"message": "historical not on plan"})
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    result = adapter.probe_historical_entitlement(datetime(2025, 12, 7, 17, tzinfo=UTC))
    assert result["entitlement"] == "NOT_ENTITLED"
    assert result["raw_payload_ref"] is None


@respx.mock
def test_historical_featured_ingest_matches_canonical_game(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2025-12-07T17:00:00Z",
                "data": [
                    {
                        "id": "event-1",
                        "home_team": "Seattle Seahawks",
                        "away_team": "New England Patriots",
                        "commence_time": "2026-09-10T00:20:00Z",
                        "bookmakers": [
                            {
                                "key": "draftkings",
                                "last_update": "2025-12-07T16:55:00Z",
                                "markets": [
                                    {
                                        "key": "h2h",
                                        "last_update": "2025-12-07T16:55:00Z",
                                        "outcomes": [
                                            {"name": "Seattle Seahawks", "price": 1.8},
                                            {"name": "New England Patriots", "price": 2.1},
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        )
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    result = ingest_historical_featured_snapshot(
        adapter,
        (_schedule_record(),),
        ObservationStore(tmp_path),
        datetime(2025, 12, 7, 17, tzinfo=UTC),
        region="us",
    )
    assert result.event_count == 1
    assert result.matched_count == 1
    assert result.observed_count == 2
    assert result.write_result.inserted_count == 2


@respx.mock
def test_period_ingest_uses_sport_level_when_additional_keys_return(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2025-12-07T17:00:00Z",
                "data": [
                    {
                        "id": "event-1",
                        "home_team": "Seattle Seahawks",
                        "away_team": "New England Patriots",
                        "commence_time": "2026-09-10T00:20:00Z",
                        "bookmakers": [
                            {
                                "key": "pinnacle",
                                "last_update": "2025-12-07T16:55:00Z",
                                "markets": [
                                    {
                                        "key": "h2h_h1",
                                        "last_update": "2025-12-07T16:55:00Z",
                                        "outcomes": [
                                            {"name": "Seattle Seahawks", "price": 1.8},
                                            {"name": "New England Patriots", "price": 2.1},
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        )
    )
    result = ingest_historical_period_snapshot(
        TheOddsApi("test-only-key", RawObjectStore(tmp_path)),
        (_schedule_record(),),
        ObservationStore(tmp_path),
        datetime(2025, 12, 7, 17, tzinfo=UTC),
    )
    assert result.matched_count == 1
    assert result.observed_count == 2
    assert result.write_result.inserted_count == 2


@respx.mock
def test_period_ingest_falls_back_to_event_odds_when_sport_level_empty(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/odds").mock(
        return_value=httpx.Response(422, json={"message": "additional markets event only"})
    )
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(
            200,
            json={"timestamp": "2025-12-07T17:00:00Z", "data": [{"id": "event-1"}]},
        )
    )
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events/event-1/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2025-12-07T17:00:00Z",
                "data": {
                    "id": "event-1",
                    "home_team": "Seattle Seahawks",
                    "away_team": "New England Patriots",
                    "commence_time": "2026-09-10T00:20:00Z",
                    "bookmakers": [
                        {
                            "key": "pinnacle",
                            "last_update": "2025-12-07T16:55:00Z",
                            "markets": [
                                {
                                    "key": "totals_q1",
                                    "last_update": "2025-12-07T16:55:00Z",
                                    "outcomes": [
                                        {"name": "Over", "price": 1.9, "point": 6.5},
                                        {"name": "Under", "price": 1.9, "point": 6.5},
                                    ],
                                }
                            ],
                        }
                    ],
                },
            },
        )
    )
    result = ingest_historical_period_snapshot(
        TheOddsApi("test-only-key", RawObjectStore(tmp_path)),
        (_schedule_record(),),
        ObservationStore(tmp_path),
        datetime(2025, 12, 7, 17, tzinfo=UTC),
    )
    assert result.matched_count == 1
    assert result.observed_count == 2

def test_quota_and_default_snapshot_helpers() -> None:
    assert remaining_quota({"x-requests-remaining": "42"}) == 42
    assert remaining_quota({}) is None
    assert remaining_quota({"x-requests-remaining": "nope"}) is None
    times = default_historical_as_of_times()
    assert len(times) == 5
    assert all(item.tzinfo is UTC for item in times)


@respx.mock
def test_historical_featured_snapshot_skips_invalid_decimal_prices(tmp_path: Path) -> None:
    """Test that historical ingestion drops quotes with price <= 1.0 (like PointsBet 2020-09-04)."""
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2020-09-04T00:15:00Z",
                "data": [
                    {
                        "id": "event-1",
                        "home_team": "Seattle Seahawks",
                        "away_team": "New England Patriots",
                        "commence_time": "2026-09-10T00:20:00Z",
                        "bookmakers": [
                            {
                                "key": "pointsbet",
                                "last_update": "2020-09-04T00:15:00Z",
                                "markets": [
                                    {
                                        "key": "h2h",
                                        "last_update": "2020-09-04T00:15:00Z",
                                        "outcomes": [
                                            {"name": "Seattle Seahawks", "price": 1.0},
                                            {"name": "New England Patriots", "price": 1.0},
                                        ],
                                    }
                                ],
                            },
                            {
                                "key": "draftkings",
                                "last_update": "2020-09-04T00:15:00Z",
                                "markets": [
                                    {
                                        "key": "h2h",
                                        "last_update": "2020-09-04T00:15:00Z",
                                        "outcomes": [
                                            {"name": "Seattle Seahawks", "price": 1.8},
                                            {"name": "New England Patriots", "price": 2.1},
                                        ],
                                    }
                                ],
                            },
                        ],
                    }
                ],
            },
        )
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    result = ingest_historical_featured_snapshot(
        adapter,
        (_schedule_record(),),
        ObservationStore(tmp_path),
        datetime(2020, 9, 4, 0, 15, tzinfo=UTC),
        region="us",
    )
    assert result.event_count == 1
    assert result.matched_count == 1
    assert result.observed_count == 2
    assert result.write_result.inserted_count == 2
    assert result.dropped_quote_count == 2


@respx.mock
def test_historical_probe_unknown_status(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(500, text="upstream")
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    result = adapter.probe_historical_entitlement(datetime(2025, 12, 7, 17, tzinfo=UTC))
    assert result["entitlement"] == "UNKNOWN"
    assert result["status_code"] == 500


@respx.mock
def test_snapshot_exists_prevents_duplicate_http_calls(tmp_path: Path) -> None:
    """Test that snapshot_exists prevents redundant API calls on resume."""
    snapshot_time = datetime(2025, 12, 7, 17, 0, tzinfo=UTC)
    
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2025-12-07T17:00:00Z",
                "data": [
                    {
                        "id": "event-1",
                        "home_team": "Seattle Seahawks",
                        "away_team": "New England Patriots",
                        "commence_time": "2026-09-10T00:20:00Z",
                        "bookmakers": [
                            {
                                "key": "draftkings",
                                "last_update": "2025-12-07T16:55:00Z",
                                "markets": [
                                    {
                                        "key": "h2h",
                                        "last_update": "2025-12-07T16:55:00Z",
                                        "outcomes": [
                                            {"name": "Seattle Seahawks", "price": 1.8},
                                            {"name": "New England Patriots", "price": 2.1},
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        )
    )
    
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    obs_store = ObservationStore(tmp_path)
    
    assert not obs_store.snapshot_exists(snapshot_time)
    
    result1 = ingest_historical_featured_snapshot(
        adapter,
        (_schedule_record(),),
        obs_store,
        snapshot_time,
        region="us",
    )
    assert result1.write_result.inserted_count == 2
    
    assert obs_store.snapshot_exists(snapshot_time)
    
    assert len(respx.calls) == 1


def test_credit_accounting_helpers() -> None:
    """Test credit extraction from quota headers."""
    from gbsv_nfl.cli_historical import _extract_credits_used
    
    assert _extract_credits_used({"x-requests-used": "10"}) == 10
    assert _extract_credits_used({"x-requests-last": "5"}) == 5
    # x-requests-last is the per-call cost; x-requests-used is cumulative.
    assert _extract_credits_used({"x-requests-used": "10", "x-requests-last": "5"}) == 5
    assert _extract_credits_used({}) == 0
    assert _extract_credits_used({"x-requests-used": "invalid"}) == 0


@respx.mock
def test_period_event_fallback_skips_events_outside_schedule(tmp_path: Path) -> None:
    """Per-event credits are only spent on listed events in the requested slot records."""
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/odds").mock(
        return_value=httpx.Response(422, json={"message": "event only"})
    )
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2025-12-07T17:00:00Z",
                "data": [
                    {
                        "id": "event-1",
                        "home_team": "Seattle Seahawks",
                        "away_team": "New England Patriots",
                        "commence_time": "2026-09-10T00:20:00Z",
                    },
                    {
                        "id": "event-other-slot",
                        "home_team": "Dallas Cowboys",
                        "away_team": "New York Giants",
                        "commence_time": "2026-09-10T20:25:00Z",
                    },
                ],
            },
        )
    )
    in_slot = respx.get(
        f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events/event-1/odds"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "2025-12-07T17:00:00Z",
                "data": {
                    "id": "event-1",
                    "home_team": "Seattle Seahawks",
                    "away_team": "New England Patriots",
                    "commence_time": "2026-09-10T00:20:00Z",
                    "bookmakers": [],
                },
            },
        )
    )
    other = respx.get(
        f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events/event-other-slot/odds"
    ).mock(return_value=httpx.Response(200, json={"data": {}}))
    result = ingest_historical_period_snapshot(
        TheOddsApi("test-only-key", RawObjectStore(tmp_path)),
        (_schedule_record(),),
        ObservationStore(tmp_path),
        datetime(2025, 12, 7, 17, tzinfo=UTC),
    )
    assert in_slot.call_count == 1
    assert other.call_count == 0
    assert result.matched_count == 1
    assert result.unmatched_event_ids == ("event-other-slot",)
