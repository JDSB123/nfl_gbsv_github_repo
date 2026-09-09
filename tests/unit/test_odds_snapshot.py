from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest

from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.ingestion.odds_snapshot import (
    _documented_returned_market_keys,
    _match_event_to_schedule,
    capture_next_odds_snapshot,
    capture_upcoming_odds_snapshots,
)
from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.storage.observations import ObservationStore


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


def test_market_request_uses_only_documented_returned_keys() -> None:
    payload = {
        "bookmakers": [
            {
                "markets": [
                    {"key": "h2h"},
                    {"key": "spreads_q1"},
                    {"key": "team_totals_h1"},
                    {"key": "player_pass_yds"},
                ]
            }
        ]
    }

    assert _documented_returned_market_keys(payload) == (
        "spreads_q1",
        "team_totals_h1",
        "h2h",
    )


def test_event_match_requires_canonical_teams_and_kickoff_tolerance() -> None:
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T00:20:00Z",
    }

    assert _match_event_to_schedule(event, (_schedule_record(),)).game.game_id == "game-1"


def test_event_match_rejects_ambiguous_or_distant_kickoff() -> None:
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T00:30:01Z",
    }

    with pytest.raises(ValueError, match="exactly one"):
        _match_event_to_schedule(event, (_schedule_record(),))


def test_odds_snapshot_ingest_is_idempotent(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    adapter = MagicMock(spec=TheOddsApi)
    adapter.list_events.return_value = ProviderResponse(
        status_code=200,
        data=[
            {
                "id": "event-1",
                "home_team": "Seattle Seahawks",
                "away_team": "New England Patriots",
                "commence_time": "2026-09-10T00:20:00Z",
            }
        ],
        quota={},
    )
    adapter.list_event_markets.return_value = ProviderResponse(
        status_code=200, data={"bookmakers": [{"markets": [{"key": "h2h"}]}]}, quota={}
    )
    adapter.fetch_event_odds.return_value = ProviderResponse(
        status_code=200,
        data={
            "id": "event-1",
            "sport_key": "americanfootball_nfl",
            "sport_title": "NFL",
            "commence_time": "2026-09-10T00:20:00Z",
            "home_team": "Seattle Seahawks",
            "away_team": "New England Patriots",
            "bookmakers": [
                {
                    "key": "draftkings",
                    "title": "DraftKings",
                    "last_update": "2026-09-01T12:00:00Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "last_update": "2026-09-01T12:00:00Z",
                            "outcomes": [
                                {"name": "Seattle Seahawks", "price": 1.91},
                                {"name": "New England Patriots", "price": 1.91},
                            ],
                        }
                    ],
                }
            ],
        },
        quota={},
        raw_payload_ref="raw/provider=test/sha256=test.json.gz",
    )

    records = (_schedule_record(),)
    now = datetime(2026, 9, 1, tzinfo=UTC)

    result1 = capture_next_odds_snapshot(adapter, records, store, now_utc=now)
    assert result1.write_result.inserted_count == 2
    assert result1.write_result.duplicate_count == 0

    result2 = capture_next_odds_snapshot(adapter, records, store, now_utc=now)
    assert result2.write_result.inserted_count == 0
    assert result2.write_result.duplicate_count == 2


def test_upcoming_odds_snapshot_ingests_matching_events_from_sport_snapshot(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    adapter = MagicMock(spec=TheOddsApi)
    adapter.list_events.return_value = ProviderResponse(
        status_code=200,
        data=[
            {
                "id": "event-1",
                "home_team": "Seattle Seahawks",
                "away_team": "New England Patriots",
                "commence_time": "2026-09-10T00:20:00Z",
            },
            {
                "id": "event-non-match",
                "home_team": "Miami Dolphins",
                "away_team": "Buffalo Bills",
                "commence_time": "2026-09-10T00:20:00Z",
            },
        ],
        quota={"x-requests-used": "1"},
    )
    adapter.fetch_sport_odds.return_value = ProviderResponse(
        status_code=200,
        data=[
            {
                "id": "event-1",
                "sport_key": "americanfootball_nfl",
                "sport_title": "NFL",
                "commence_time": "2026-09-10T00:20:00Z",
                "home_team": "Seattle Seahawks",
                "away_team": "New England Patriots",
                "bookmakers": [
                    {
                        "key": "draftkings",
                        "title": "DraftKings",
                        "last_update": "2026-09-01T12:00:00Z",
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": "2026-09-01T12:00:00Z",
                                "outcomes": [
                                    {"name": "Seattle Seahawks", "price": 1.91},
                                    {"name": "New England Patriots", "price": 1.91},
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
        quota={"x-requests-remaining": "999"},
        raw_payload_ref="raw/provider=test/sha256=test.json.gz",
    )

    records = (_schedule_record(),)
    now = datetime(2026, 9, 1, tzinfo=UTC)

    result = capture_upcoming_odds_snapshots(adapter, records, store, now_utc=now)

    assert result.selected_event_count == 1
    assert result.matched_event_count == 1
    assert result.missing_odds_event_count == 0
    assert result.observed_count == 2
    assert result.inserted_count == 2
    assert result.duplicate_count == 0
