from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from gbsv_nfl.providers.the_odds_api import BASE_URL, NFL_SPORT_KEY, TheOddsApi, validate_regions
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


def test_validate_regions_normalizes_and_rejects_unknown() -> None:
    assert validate_regions("us") == "us"
    assert validate_regions(" US , Eu , us2 ") == "us,eu,us2"
    assert validate_regions("us,us,eu") == "us,eu"
    with pytest.raises(ValueError, match="at least one"):
        validate_regions("  ,  ")
    with pytest.raises(ValueError, match="unknown Odds API region"):
        validate_regions("us,mars")


def test_capabilities_distinguish_documentation_from_actual_availability(tmp_path: Path) -> None:
    capabilities = TheOddsApi("test-only-key", RawObjectStore(tmp_path)).capabilities()
    assert capabilities["sport_key"] == NFL_SPORT_KEY
    assert capabilities["actual_availability"].startswith("requires live")


@respx.mock
def test_historical_endpoints_use_documented_paths(tmp_path: Path) -> None:
    events_route = respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(200, json=[])
    )
    odds_route = respx.get(
        f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events/event-1/odds"
    ).mock(return_value=httpx.Response(200, json={"bookmakers": []}))

    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    snapshot = datetime(2026, 9, 1, 23, 59, tzinfo=UTC)
    assert adapter.list_historical_events(snapshot).status_code == 200
    assert (
        adapter.fetch_historical_event_odds("event-1", ("h2h", "spreads"), snapshot).status_code
        == 200
    )
    assert events_route.called and odds_route.called


def test_historical_endpoints_validate_inputs(tmp_path: Path) -> None:
    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    naive_snapshot = datetime(2026, 9, 1, 23, 59)
    with pytest.raises(ValueError, match="timezone-aware"):
        adapter.list_historical_events(naive_snapshot)
    with pytest.raises(ValueError, match="event_id"):
        adapter.fetch_historical_event_odds(
            "", ("h2h",), datetime(2026, 9, 1, 23, 59, tzinfo=UTC)
        )


@respx.mock
def test_historical_envelopes_are_unwrapped(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events").mock(
        return_value=httpx.Response(200, json={"timestamp": "t", "data": [{"id": "e1"}]})
    )
    respx.get(f"{BASE_URL}/historical/sports/{NFL_SPORT_KEY}/events/e1/odds").mock(
        return_value=httpx.Response(
            200,
            json={
                "timestamp": "t",
                "data": {"id": "e1", "home_team": "A", "away_team": "B", "bookmakers": []},
            },
        )
    )

    adapter = TheOddsApi("test-only-key", RawObjectStore(tmp_path))
    snapshot = datetime(2026, 9, 1, 23, 59, tzinfo=UTC)
    events = adapter.list_historical_events(snapshot)
    odds = adapter.fetch_historical_event_odds("e1", ("h2h",), snapshot)

    assert isinstance(events.data, list)
    assert events.data[0]["id"] == "e1"
    assert isinstance(odds.data, dict)
    assert odds.data["id"] == "e1"
