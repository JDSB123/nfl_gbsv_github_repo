from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from gbsv_nfl.providers.the_odds_api import BASE_URL, NFL_SPORT_KEY, TheOddsApi
from gbsv_nfl.storage.raw import RawObjectStore


@respx.mock
def test_healthcheck_preserves_response_and_quota_metadata(tmp_path: Path) -> None:
    route = respx.get("https://api.the-odds-api.com/v4/sports").mock(
        return_value=httpx.Response(
            200,
            json=[{"key": NFL_SPORT_KEY, "title": "NFL", "active": True}],
            headers={"x-requests-remaining": "999", "x-requests-used": "1"},
        )
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    response = adapter.healthcheck()
    assert route.called
    assert response.status_code == 200
    assert response.data[0]["key"] == NFL_SPORT_KEY
    assert response.quota == {"x-requests-remaining": "999", "x-requests-used": "1"}


def test_adapter_requires_a_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not configured"):
        TheOddsApi("", RawObjectStore(tmp_path))


@respx.mock
def test_event_and_market_requests_use_documented_paths(tmp_path: Path) -> None:
    events_route = respx.get(f"{BASE_URL}/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(200, json=[])
    )
    markets_route = respx.get(f"{BASE_URL}/sports/{NFL_SPORT_KEY}/events/event-1/markets").mock(
        return_value=httpx.Response(200, json={"bookmakers": []})
    )
    odds_route = respx.get(f"{BASE_URL}/sports/{NFL_SPORT_KEY}/events/event-1/odds").mock(
        return_value=httpx.Response(200, json={"bookmakers": []})
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))

    assert adapter.list_events().data == []
    assert adapter.list_event_markets("event-1").status_code == 200
    assert adapter.fetch_event_odds("event-1", ("h2h", "spreads_q1")).status_code == 200
    assert events_route.called and markets_route.called and odds_route.called


def test_adapter_rejects_unverified_or_empty_market_requests(tmp_path: Path) -> None:
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    with pytest.raises(ValueError, match="event_id"):
        adapter.list_event_markets("")
    with pytest.raises(ValueError, match="documented scope"):
        adapter.fetch_event_odds("event-1", ("guessed_market",))
    with pytest.raises(ValueError, match="documented scope"):
        adapter.fetch_event_odds("event-1", ())


def test_capabilities_distinguish_documentation_from_actual_availability(tmp_path: Path) -> None:
    capabilities = TheOddsApi("test-only-key", RawObjectStore(tmp_path)).capabilities()
    assert capabilities["sport_key"] == NFL_SPORT_KEY
    assert capabilities["actual_availability"].startswith("requires live")


@respx.mock
def test_live_book_probe_requests_us_and_eu_and_classifies_pinnacle(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "evt-1",
                    "home_team": "Seattle Seahawks",
                    "away_team": "New England Patriots",
                    "commence_time": "2026-09-10T00:20:00Z",
                }
            ],
        )
    )
    odds_route = respx.get(f"{BASE_URL}/sports/{NFL_SPORT_KEY}/events/evt-1/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "evt-1",
                "bookmakers": [
                    {"key": "pinnacle", "markets": [{"key": "h2h", "outcomes": []}]},
                    {"key": "draftkings", "markets": [{"key": "h2h", "outcomes": []}]},
                ],
            },
        )
    )
    payload = TheOddsApi("test-only-key", RawObjectStore(tmp_path)).probe_live_books()
    assert odds_route.called
    assert odds_route.calls.last.request.url.params["regions"] == "us,eu"
    assert payload["pinnacle_present"] is True
    assert payload["sharp_present"] is True
    assert payload["book_count"] == 2


@respx.mock
def test_historical_additional_markets_probe_records_returned_keys(tmp_path: Path) -> None:
    as_of = "2025-12-07T17:00:00Z"
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(
            200,
            json={"timestamp": as_of, "data": [{"id": "hist-evt"}]},
        )
    )
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events/hist-evt/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": as_of,
                "data": {
                    "id": "hist-evt",
                    "bookmakers": [{"key": "pinnacle", "markets": [{"key": "h2h_q1"}]}],
                },
            },
        )
    )
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    payload = adapter.probe_historical_additional_markets(datetime(2025, 12, 7, 17, tzinfo=UTC))
    assert payload["entitlement"] == "ENTITLED"
    assert payload["returned_market_keys"] == ["h2h_q1"]
    assert "h2h" not in payload["requested_markets"]
