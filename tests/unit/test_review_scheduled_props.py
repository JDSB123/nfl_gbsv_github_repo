"""Scheduled props reach the real capture/parser path through a mocked HTTP transport."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import SecretStr

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
from gbsv_nfl.ingestion import scheduled_odds
from gbsv_nfl.props import rec_yds_over, solo_tackles_under, tackles_assists_under
from gbsv_nfl.props.rec_yds_over import _Store
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.the_odds_api import PLAYER_PROP_MARKET_KEYS, TheOddsApi
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.raw import RawObjectStore

KICKOFF = datetime(2026, 10, 20, 0, 0, tzinfo=UTC)
LAYERS = (rec_yds_over, solo_tackles_under, tackles_assists_under)


def _record(now: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id="test-only-scheduled-props",
        season=2026,
        season_type="REG",
        week=7,
        scheduled_start_utc=KICKOFF,
        home_team_id="SEA",
        away_team_id="DEN",
        status=GameStatus.SCHEDULED,
        created_at_utc=now,
        updated_at_utc=now,
    )
    return NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            game_id=game.game_id,
            provider="test-only",
            provider_event_id="test-only-event",
            first_seen_at_utc=now,
            last_seen_at_utc=now,
            method="test-only",
            confidence=1.0,
        ),
        venue_observation=VenueRoofObservation(
            venue_id="test-only-venue",
            source="test-only",
            source_venue_id="test-only-venue",
            source_venue_name="Test Venue",
            roof=RoofType.OUTDOORS,
            observed_for_game_id=game.game_id,
            observed_at_utc=now,
        ),
        source_gameday="2026-10-19",
        source_gametime="20:00",
        source_timezone="America/New_York",
        is_neutral_site=False,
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
        source_row_sha256="test-only-row",
        raw_payload_ref="test-only/raw",
        source_quality_flags=(),
    )


@pytest.mark.parametrize(
    "hours_before,props_enabled,expect_props",
    [(2.0, True, True), (10.0, True, False), (2.0, False, False)],
)
def test_scheduled_closing_capture_requests_and_persists_both_prop_sides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hours_before: float,
    props_enabled: bool,
    expect_props: bool,
) -> None:
    now = KICKOFF - timedelta(hours=hours_before)
    record = _record(now)
    event = {
        "id": "test-only-provider-event",
        "sport_key": "americanfootball_nfl",
        "commence_time": KICKOFF.isoformat(),
        "home_team": "Seattle Seahawks",
        "away_team": "Denver Broncos",
    }
    market_keys = tuple(layer.MARKET for layer in LAYERS)
    requested: list[tuple[str, ...]] = []

    def payload(keys: tuple[str, ...]) -> dict[str, Any]:
        markets = []
        for key in keys:
            outcomes = (
                [
                    {"name": event["home_team"], "price": 1.91},
                    {"name": event["away_team"], "price": 1.91},
                ]
                if key == "h2h"
                else [
                    {"name": "Over", "description": "Test Player", "point": 6.5, "price": 1.8},
                    {"name": "Under", "description": "Test Player", "point": 6.5, "price": 2.0},
                ]
            )
            markets.append({"key": key, "last_update": now.isoformat(), "outcomes": outcomes})
        return {
            **event,
            "bookmakers": [
                {"key": "draftkings", "last_update": now.isoformat(), "markets": markets}
            ],
        }

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/events"):
            return httpx.Response(200, json=[event])
        if request.url.path.endswith("/markets"):
            return httpx.Response(200, json=payload(("h2h", *market_keys)))
        assert request.url.path.endswith("/odds")
        assert request.url.params["oddsFormat"] == "decimal"
        keys = tuple(request.url.params["markets"].split(","))
        requested.append(keys)
        requested_props = tuple(key for key in keys if key in market_keys)
        return httpx.Response(200, json=payload(requested_props or ("h2h",)))

    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    store = _Store(tmp_path)

    def sink(
        captured_record: NflverseScheduleRecord, body: dict[str, Any], captured_at: datetime
    ) -> None:
        for layer in LAYERS:
            layer.record_quotes(store, captured_record, body, captured_at)

    monkeypatch.chdir(tmp_path)
    settings = Settings(
        the_odds_api_key=SecretStr("unit-test-only"),
        the_odds_api_regions="us",
        gbsv_nfl_data_dir=tmp_path,
        scheduled_odds_ingestion_enabled=True,
        odds_capture_enable_player_props=props_enabled,
        odds_capture_enable_alternates=False,
        odds_capture_enable_sharp_batch=False,
        odds_capture_enable_exchange_batch=False,
        odds_capture_tackle_extra_books=False,
        betsapi_props_capture_enabled=False,
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        adapter = TheOddsApi("unit-test-only", RawObjectStore(tmp_path), client=client)
        with (
            patch.object(scheduled_odds, "NflverseSchedules") as schedules,
            patch.object(scheduled_odds, "TheOddsApi", return_value=adapter),
            patch.object(scheduled_odds, "_rec_yds_props_sink", return_value=sink),
        ):
            schedules.return_value.fetch.return_value.records = (record,)
            result = scheduled_odds.run_scheduled_ingestion(settings, 2026, now_utc=now)

    assert result.skipped_reason is None
    assert result.captured is not None and result.captured.observed_count == 2
    prop_requests = [keys for keys in requested if set(keys) & set(market_keys)]
    assert bool(prop_requests) is expect_props
    if expect_props:
        assert len(prop_requests) == 1 and set(prop_requests[0]) == set(market_keys)
    for layer in LAYERS:
        document = store.get(f"{layer.PREFIX}/quotes/{record.game.game_id}.json")
        if not expect_props:
            assert document is None
            continue
        assert document is not None
        close = document["close"]
        assert close["snap_utc"] == now.isoformat()
        assert close["provider_event_id"] == event["id"]
        assert close["book_timestamps_utc"]["draftkings"] == now.isoformat()
        assert close["lines"]["Test Player"] == {
            "Over": {"6.5": {"draftkings": -125.0}},
            "Under": {"6.5": {"draftkings": 100.0}},
        }


@pytest.mark.parametrize(
    "hours_before,force_reason",
    [(24.0, None), (6.0, None), (2.0, None), (0.4, "closing:test-only-scheduled-props")],
)
def test_default_schedule_captures_game_odds_without_player_props(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hours_before: float,
    force_reason: str | None,
) -> None:
    """Enabled game ingestion never opts into props, even with available props and a token."""
    monkeypatch.chdir(tmp_path)
    for flag in (
        "ODDS_CAPTURE_ENABLE_PLAYER_PROPS",
        "ODDS_CAPTURE_TACKLE_EXTRA_BOOKS",
        "BETSAPI_PROPS_CAPTURE_ENABLED",
    ):
        monkeypatch.delenv(flag, raising=False)
        monkeypatch.delenv(flag.lower(), raising=False)
    now = KICKOFF - timedelta(hours=hours_before)
    record = _record(now)
    event = {
        "id": "test-only-provider-event",
        "sport_key": "americanfootball_nfl",
        "commence_time": KICKOFF.isoformat(),
        "home_team": "Seattle Seahawks",
        "away_team": "Denver Broncos",
    }
    game_market: dict[str, Any] = {
        "key": "h2h",
        "last_update": now.isoformat(),
        "outcomes": [
            {"name": event["home_team"], "price": 1.91},
            {"name": event["away_team"], "price": 1.91},
        ],
    }
    requested: list[tuple[str, ...]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/events"):
            return httpx.Response(200, json=[event])
        markets = [game_market]
        if request.url.path.endswith("/markets"):
            markets = [game_market, *({"key": key} for key in PLAYER_PROP_MARKET_KEYS)]
        else:
            assert request.url.path.endswith("/odds")
            keys = tuple(request.url.params["markets"].split(","))
            requested.append(keys)
            assert not set(keys).intersection(PLAYER_PROP_MARKET_KEYS)
        return httpx.Response(
            200,
            json={
                **event,
                "bookmakers": [
                    {"key": "draftkings", "last_update": now.isoformat(), "markets": markets}
                ],
            },
        )

    settings = Settings(
        the_odds_api_key=SecretStr("unit-test-only"),
        the_odds_api_regions="us",
        gbsv_nfl_data_dir=tmp_path,
        store_backend="sqlite",
        scheduled_odds_ingestion_enabled=True,
        betsapi_token=SecretStr("unit-test-only"),
        odds_capture_enable_player_props=False,  # Explicitly disable for this test
    )
    assert settings.odds_capture_enable_player_props is False
    assert settings.odds_capture_tackle_extra_books is False
    assert settings.betsapi_props_capture_enabled is False
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        adapter = TheOddsApi("unit-test-only", RawObjectStore(tmp_path), client=client)
        with (
            patch.object(scheduled_odds, "NflverseSchedules") as schedules,
            patch.object(scheduled_odds, "TheOddsApi", return_value=adapter),
            patch.object(
                scheduled_odds,
                "_rec_yds_props_sink",
                side_effect=AssertionError("default capture initialized player-prop sinks"),
            ) as prop_sink,
            patch(
                "gbsv_nfl.ingestion.betsapi_props.capture_bet365_props",
                side_effect=AssertionError("default capture requested BetsAPI player props"),
            ) as bet365_capture,
            patch(
                "gbsv_nfl.ingestion.odds_snapshot.merge_tackle_extra_books",
                side_effect=AssertionError("default capture requested extra tackle books"),
            ) as extra_tackle_books,
        ):
            schedules.return_value.fetch.return_value.records = (record,)
            result = scheduled_odds.run_scheduled_ingestion(
                settings, 2026, now_utc=now, force_reason=force_reason
            )
            prop_sink.assert_not_called()
            bet365_capture.assert_not_called()
            extra_tackle_books.assert_not_called()

    assert result.skipped_reason is None
    assert result.captured is not None and result.captured.observed_count == 2
    # Detail capture requests only what the event offers; the one sport-wide FG featured
    # refresh for games beyond the detail budget follows (never player props).
    assert requested == [("h2h",), ("h2h", "spreads", "totals")]
    assert not (tmp_path / "props").exists()
