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
    _select_upcoming_matching_events,
    capture_event_with_precheck_and_batching,
    capture_next_odds_snapshot,
    capture_next_odds_snapshots,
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
    # Two same-teams games in the week window, both > 30 minutes off: ambiguous.
    record1 = _schedule_record()
    game2 = record1.game.model_copy(
        update={
            "game_id": "game-2",
            "scheduled_start_utc": datetime(2026, 9, 11, 0, 15, tzinfo=UTC),
        }
    )
    record2 = cast(NflverseScheduleRecord, SimpleNamespace(game=game2))
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T12:15:00Z",
    }

    with pytest.raises(ValueError, match="exactly one"):
        _match_event_to_schedule(event, (record1, record2))

    # Same teams but outside the week window: no match.
    far = {**event, "commence_time": "2026-09-17T00:15:00Z"}
    with pytest.raises(ValueError, match="exactly one"):
        _match_event_to_schedule(far, (_schedule_record(),))


def test_event_match_accepts_15_minute_offset_with_relaxed_tolerance() -> None:
    """Test that events with 15-minute kickoff differences are matched when teams align."""
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T00:30:00Z",  # 15 minutes after scheduled 00:15
    }

    result = _match_event_to_schedule(event, (_schedule_record(),))
    assert result.game.game_id == "game-1"


def test_event_match_picks_closest_candidate_when_multiple_within_relaxed_tolerance() -> None:
    """When multiple games match relaxed tolerance, pick the closest."""
    # Create two games with the same teams but different kickoffs
    record1 = _schedule_record()
    game2 = record1.game.model_copy(
        update={
            "game_id": "game-2",
            "scheduled_start_utc": datetime(2026, 9, 10, 0, 45, tzinfo=UTC),
        }
    )
    record2 = cast(NflverseScheduleRecord, SimpleNamespace(game=game2))

    # Event at 00:35 is closer to game-2 (00:45) than game-1 (00:15)
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T00:35:00Z",
    }

    result = _match_event_to_schedule(event, (record1, record2))
    assert result.game.game_id == "game-2"


def test_event_match_beyond_30_minutes_needs_unique_same_week_game(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Beyond 30 minutes, the only same-teams game in the week matches and is logged."""
    event = {
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2026-09-10T00:46:00Z",  # 31 minutes after scheduled 00:15
    }

    with caplog.at_level("WARNING"):
        result = _match_event_to_schedule(event, (_schedule_record(),))
    assert result.game.game_id == "game-1"
    assert "KICKOFF_MISMATCH" in caplog.text


def _game(game_id: str, home: str, away: str, kickoff: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=11,
        scheduled_start_utc=kickoff,
        home_team_id=home,
        away_team_id=away,
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 11, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 11, 1, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


def test_event_match_handles_swapped_kickoffs_jax_nyg_pit_phi() -> None:
    """2026-11-22: nflverse had JAX@NYG 18:00Z / PIT@PHI 21:25Z; the league swapped them."""
    schedule = (
        _game("jax-nyg", "NYG", "JAX", datetime(2026, 11, 22, 18, 0, tzinfo=UTC)),
        _game("pit-phi", "PHI", "PIT", datetime(2026, 11, 22, 21, 25, tzinfo=UTC)),
        _game("lv-den", "DEN", "LV", datetime(2026, 11, 22, 21, 25, tzinfo=UTC)),
    )
    pit_phi = {
        "home_team": "Philadelphia Eagles",
        "away_team": "Pittsburgh Steelers",
        "commence_time": "2026-11-22T18:00:00Z",
    }
    jax_nyg = {
        "home_team": "New York Giants",
        "away_team": "Jacksonville Jaguars",
        "commence_time": "2026-11-22T21:25:00Z",
    }
    assert _match_event_to_schedule(pit_phi, schedule).game.game_id == "pit-phi"
    assert _match_event_to_schedule(jax_nyg, schedule).game.game_id == "jax-nyg"


def test_select_upcoming_events_logs_unmatched_events(caplog: pytest.LogCaptureFixture) -> None:
    """Unmatched events should be logged with details instead of silently skipped."""
    import logging

    caplog.set_level(logging.WARNING, logger="gbsv_nfl.ingestion.odds_snapshot")

    events_payload = [
        {
            "id": "event-match",
            "home_team": "Seattle Seahawks",
            "away_team": "New England Patriots",
            "commence_time": "2026-09-10T00:20:00Z",
        },
        {
            "id": "event-nomatch",
            "home_team": "Green Bay Packers",
            "away_team": "Chicago Bears",
            "commence_time": "2026-09-10T00:20:00Z",  # Teams not in schedule
        },
    ]

    now = datetime(2026, 9, 1, tzinfo=UTC)
    result = _select_upcoming_matching_events(events_payload, (_schedule_record(),), now)

    # Only the matching event should be in results
    assert len(result) == 1
    assert result[0][2].game.game_id == "game-1"

    # The unmatched event should be logged
    assert any("Unmatched event skipped" in record.message for record in caplog.records)
    assert any("event-nomatch" in record.message for record in caplog.records)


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
    assert result.dropped_quote_count == 0


def _two_game_records() -> tuple[NflverseScheduleRecord, ...]:
    base = _schedule_record().game
    second = base.model_copy(
        update={
            "game_id": "game-2",
            "scheduled_start_utc": datetime(2026, 9, 13, 17, 0, tzinfo=UTC),
            "home_team_id": "PHI",
            "away_team_id": "DAL",
        }
    )
    third = base.model_copy(
        update={
            "game_id": "game-3",
            "scheduled_start_utc": datetime(2026, 9, 13, 20, 25, tzinfo=UTC),
            "home_team_id": "MIA",
            "away_team_id": "BUF",
        }
    )
    return tuple(
        cast(NflverseScheduleRecord, SimpleNamespace(game=game)) for game in (base, second, third)
    )


def _event_odds(event_id: str, home: str, away: str, kickoff: str) -> dict[str, object]:
    return {
        "id": event_id,
        "sport_key": "americanfootball_nfl",
        "sport_title": "NFL",
        "commence_time": kickoff,
        "home_team": home,
        "away_team": away,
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
                            {"name": home, "price": 1.91},
                            {"name": away, "price": 1.91},
                        ],
                    },
                    {
                        "key": "team_totals",
                        "last_update": "2026-09-01T12:00:00Z",
                        "outcomes": [
                            {
                                "name": "Over",
                                "description": "Unmappable Team Label",
                                "price": 1.9,
                                "point": 21.5,
                            },
                            {
                                "name": "Under",
                                "description": "Unmappable Team Label",
                                "price": 1.9,
                                "point": 21.5,
                            },
                        ],
                    },
                ],
            }
        ],
    }


def test_capture_next_odds_snapshots_honors_event_budget_and_records_skips(
    tmp_path: Path,
) -> None:
    """max_events=N captures the N nearest matched events; a dead event is a recorded skip."""
    store = ObservationStore(tmp_path)
    adapter = MagicMock(spec=TheOddsApi)
    adapter.list_events.return_value = ProviderResponse(
        status_code=200,
        data=[
            {
                "id": "event-3",
                "home_team": "Miami Dolphins",
                "away_team": "Buffalo Bills",
                "commence_time": "2026-09-13T20:25:00Z",
            },
            {
                "id": "event-1",
                "home_team": "Seattle Seahawks",
                "away_team": "New England Patriots",
                "commence_time": "2026-09-10T00:20:00Z",
            },
            {
                "id": "event-2",
                "home_team": "Philadelphia Eagles",
                "away_team": "Dallas Cowboys",
                "commence_time": "2026-09-13T17:00:00Z",
            },
        ],
        quota={"x-requests-used": "1"},
    )

    def list_markets(event_id: str, *, region: str) -> ProviderResponse:
        del region
        if event_id == "event-2":
            # Provider has not opened this event's markets yet.
            return ProviderResponse(status_code=200, data={"bookmakers": []}, quota={})
        return ProviderResponse(
            status_code=200,
            data={"bookmakers": [{"markets": [{"key": "h2h"}, {"key": "team_totals"}]}]},
            quota={"x-requests-remaining": "900"},
        )

    def fetch_odds(event_id: str, market_keys: tuple[str, ...], *, region: str) -> ProviderResponse:
        del market_keys, region
        payloads = {
            "event-1": _event_odds(
                "event-1",
                "Seattle Seahawks",
                "New England Patriots",
                "2026-09-10T00:20:00Z",
            ),
            "event-3": _event_odds(
                "event-3", "Miami Dolphins", "Buffalo Bills", "2026-09-13T20:25:00Z"
            ),
        }
        return ProviderResponse(
            status_code=200,
            data=payloads[event_id],
            quota={},
            raw_payload_ref=f"raw/provider=test/sha256={event_id}.json.gz",
        )

    adapter.list_event_markets.side_effect = list_markets
    adapter.fetch_event_odds.side_effect = fetch_odds
    now = datetime(2026, 9, 1, tzinfo=UTC)

    result = capture_next_odds_snapshots(
        adapter, _two_game_records(), store, max_events=3, now_utc=now
    )

    assert result.requested_event_limit == 3
    assert result.candidate_event_count == 3
    # Nearest-first ordering, not provider ordering.
    assert result.game_ids == ("game-1", "game-3")
    assert [item.game_id for item in result.skipped] == ["game-2"]
    assert "no documented 15-cell market keys" in result.skipped[0].reason
    assert result.observed_count == 4
    assert result.inserted_count == 4
    assert result.dropped_quote_count == 4
    assert adapter.list_events.call_count == 1
    assert adapter.fetch_event_odds.call_count == 2
    assert len(store.all()) == 4
    assert len(store.dropped_quotes()) == 4
    assert {item.game_id for item in store.dropped_quotes()} == {"game-1", "game-3"}

    as_dict = result.as_dict()
    assert as_dict["captured_event_count"] == 2
    assert as_dict["skipped_event_count"] == 1
    assert as_dict["game_ids"] == ["game-1", "game-3"]
    assert as_dict["events"][0]["dropped_quote_count"] == 2
    assert as_dict["skipped"][0]["game_id"] == "game-2"

    # A smaller budget captures only the nearest event and never calls the others.
    adapter.fetch_event_odds.reset_mock()
    single = capture_next_odds_snapshots(
        adapter, _two_game_records(), store, max_events=1, now_utc=now
    )
    assert single.game_ids == ("game-1",)
    assert single.skipped == ()
    assert adapter.fetch_event_odds.call_count == 1


def test_capture_next_odds_snapshots_rejects_zero_budget(tmp_path: Path) -> None:
    adapter = MagicMock(spec=TheOddsApi)
    with pytest.raises(ValueError, match="at least 1"):
        capture_next_odds_snapshots(
            adapter, (_schedule_record(),), ObservationStore(tmp_path), max_events=0
        )
    adapter.list_events.assert_not_called()


def test_capture_next_odds_snapshot_single_raises_skip_reason(tmp_path: Path) -> None:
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
        status_code=200, data={"bookmakers": []}, quota={}
    )
    with pytest.raises(ValueError, match="no documented 15-cell market keys"):
        capture_next_odds_snapshot(
            adapter,
            (_schedule_record(),),
            ObservationStore(tmp_path),
            now_utc=datetime(2026, 9, 1, tzinfo=UTC),
        )


def test_precheck_capture_step6_requests_player_props_and_calls_sink(tmp_path: Path) -> None:
    adapter = MagicMock(spec=TheOddsApi)
    adapter.list_event_markets.return_value = ProviderResponse(
        status_code=200,
        data={
            "bookmakers": [
                {"key": "draftkings", "markets": [{"key": "h2h"}, {"key": "player_reception_yds"}]}
            ]
        },
        quota={},
    )
    payload = {
        "id": "event-1",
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
    adapter.fetch_event_odds.return_value = ProviderResponse(
        status_code=200, data=payload, quota={}, raw_payload_ref="raw/provider=test/e1.json.gz"
    )
    sink = MagicMock()
    capture_event_with_precheck_and_batching(
        adapter,
        "event-1",
        _schedule_record(),
        ObservationStore(tmp_path),
        region="us",
        now=datetime(2026, 9, 1, tzinfo=UTC),
        enable_alternates=False,
        enable_sharp_batch=False,
        enable_exchange_batch=False,
        enable_player_props=True,
        props_sink=sink,
    )
    requested = [call.args[1] for call in adapter.fetch_event_odds.call_args_list]
    assert any("player_reception_yds" in keys for keys in requested)
    sink.assert_called_once()


def test_fetch_event_odds_accepts_player_prop_keys() -> None:
    api = TheOddsApi.__new__(TheOddsApi)
    api._get = MagicMock(return_value=(ProviderResponse(status_code=200, data={}, quota={}), None))  # type: ignore[method-assign]
    api.fetch_event_odds("event-1", ("player_reception_yds",))
    with pytest.raises(ValueError):
        api.fetch_event_odds("event-1", ("h2h", "player_reception_yds"))
