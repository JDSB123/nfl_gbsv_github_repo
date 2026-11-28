"""Tackle Under coverage: extra books, T-6h fallback snapshot, bet365 shadow quotes."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from gbsv_nfl.ingestion.betsapi_props import capture_bet365_props
from gbsv_nfl.ingestion.odds_snapshot import merge_tackle_extra_books
from gbsv_nfl.props import bet365_tackles as b365
from gbsv_nfl.props import solo_tackles_under as solo
from gbsv_nfl.props import tackles_assists_under as ta
from gbsv_nfl.props.rec_yds_over import _Store
from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.providers.the_odds_api import (
    TACKLE_EXTRA_BOOKMAKERS,
    TACKLE_PROP_MARKET_KEYS,
    TheOddsApi,
)

KICK = datetime(2026, 10, 18, 17, 0, tzinfo=UTC)


def _rec(game_id: str = "nfl-g7") -> Any:
    return SimpleNamespace(
        game=SimpleNamespace(
            game_id=game_id,
            season=2026,
            week=7,
            scheduled_start_utc=KICK,
            home_team_id="KC",
            away_team_id="BUF",
        )
    )


def _book(key: str, market: str, over: float, under: float, point: float) -> dict[str, Any]:
    outs = [
        {"name": "Over", "description": "Joe Linebacker", "point": point, "price": over},
        {"name": "Under", "description": "Joe Linebacker", "point": point, "price": under},
    ]
    return {"key": key, "markets": [{"key": market, "outcomes": outs}]}


def test_book_sets_include_validated_extra_books_only() -> None:
    for book in ("espnbet", "hardrockbet", "betrivers", "betonlineag"):
        assert book in solo.BOOKS and book in ta.BOOKS
    for book in ("novig", "prophetx", "unibet", "tabtouch", "bet365", "fliff"):
        assert book not in solo.BOOKS and book not in ta.BOOKS
    assert set(TACKLE_EXTRA_BOOKMAKERS) <= set(solo.EXTRA_BOOKS) | solo.EXCLUDED_BOOKS
    assert len(TACKLE_EXTRA_BOOKMAKERS) <= 10  # one region-equivalent per market


def test_extract_lines_keeps_extra_books_drops_unvalidated() -> None:
    payload = {
        "bookmakers": [
            _book("hardrockbet", solo.MARKET, 1.9, 1.9, 3.5),
            _book("novig", solo.MARKET, 1.9, 1.9, 3.5),
            _book("betrivers", ta.MARKET, 1.9, 1.9, 6.5),
        ]
    }
    assert set(solo.extract_lines(payload)["Joe Linebacker"]["Under"]["3.5"]) == {"hardrockbet"}
    assert set(ta.extract_lines(payload)["Joe Linebacker"]["Under"]["6.5"]) == {"betrivers"}


def test_snapshot_tag_slots() -> None:
    assert solo.snapshot_tag({}, 24.4) == "t24"
    assert solo.snapshot_tag({"t24": {"hours_to_kickoff": 24.1}}, 25.0) is None
    assert solo.snapshot_tag({}, 6.0) == "t6"
    assert solo.snapshot_tag({"t6": {"hours_to_kickoff": 6.4}}, 6.0) == "t6"
    assert solo.snapshot_tag({"t6": {"hours_to_kickoff": 6.0}}, 5.6) is None
    assert solo.snapshot_tag({}, 12.0) is None
    assert solo.snapshot_tag({}, 2.0) == "close"
    assert solo.snapshot_tag({}, 0.0) is None


@pytest.mark.parametrize("layer", [solo, ta])
def test_fallback_t6_prices_game_without_t24(
    layer: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    store = _Store(tmp_path)
    point = 6.5 if layer is solo else 7.5
    payload = {"bookmakers": [_book("hardrockbet", layer.MARKET, 1.87, 1.95, point)]}
    # T-12h: outside every slot (not recorded); T-6h: fallback slot.
    assert layer.record_quotes(store, _rec(), payload, KICK - timedelta(hours=12)) is None
    if layer is solo:
        monkeypatch.setattr(solo, "_seed_rows", lambda: [])
        hist = [
            {"season": 2026, "week": w, "team": "KC", "name": "Joe Linebacker", "solo": 3.0}
            for w in range(1, 7)
        ]
        box = {"games": {"e1": {"week": 6, "teams": ["BUF", "KC"], "rows": hist}}}
        monkeypatch.setattr(solo, "refresh_season_box_scores", lambda *a, **k: box)
    else:
        monkeypatch.setattr(ta, "seed_state", lambda: {})
        row = {"season": 2026, "team": "KC", "name": "Joe Linebacker", "solo": 2.0, "total": 3.0}
        box = {
            "games": {
                f"e{w}": {"week": w, "teams": ["BUF", "KC"], "rows": [dict(row, week=w)]}
                for w in range(1, 7)
            }
        }
        monkeypatch.setattr(solo, "refresh_season_box_scores", lambda *a, **k: box)
        monkeypatch.setattr(
            ta, "load_snap_weeks", lambda *a, **k: {w: {"joelinebacker"} for w in range(1, 7)}
        )
    before = layer.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=KICK - timedelta(hours=13))
    assert before["picks"] == []
    assert layer.record_quotes(store, _rec(), payload, KICK - timedelta(hours=6)) == "t6"
    out = layer.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=KICK - timedelta(hours=5.9))
    (pick,) = out["picks"]
    assert pick["side"] == "Under" and pick["price_snapshot"] == "t6"
    assert pick["books"] == {"hardrockbet": pytest.approx(-105.3, abs=0.1)}


def test_t24_wins_over_t6_when_both_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    store = _Store(tmp_path)
    p24 = {"bookmakers": [_book("draftkings", solo.MARKET, 1.87, 1.95, 6.5)]}
    p6 = {"bookmakers": [_book("draftkings", solo.MARKET, 1.5, 2.6, 6.5)]}
    solo.record_quotes(store, _rec(), p24, KICK - timedelta(hours=24))
    solo.record_quotes(store, _rec(), p6, KICK - timedelta(hours=6))
    q = store.get(f"{solo.PREFIX}/quotes/nfl-g7.json")
    assert q is not None
    tag, snap = solo.pricing_snapshot(q) or ("", {})
    assert tag == "t24" and snap["hours_to_kickoff"] == 24.0
    assert solo.pricing_snapshot({"t24": {"lines": {}}, "t6": {"lines": {"x": {}}}}) is not None
    assert solo.pricing_snapshot({}) is None


def _adapter_with_extra(data: Any) -> MagicMock:
    adapter = MagicMock(spec=TheOddsApi)
    adapter.fetch_event_odds_with_bookmakers.return_value = ProviderResponse(
        status_code=200, data=data, quota={"x-requests-last": "2"}
    )
    return adapter


def test_merge_extra_books_adds_new_books_without_mutating() -> None:
    base = {"id": "e1", "bookmakers": [_book("draftkings", solo.MARKET, 1.9, 1.9, 3.5)]}
    extra = {
        "id": "e1",
        "home_team": "Kansas City Chiefs",
        "bookmakers": [
            _book("draftkings", solo.MARKET, 2.5, 1.5, 3.5),
            _book("fliff", solo.MARKET, 1.9, 1.9, 3.5),
        ],
    }
    adapter = _adapter_with_extra(extra)
    quota: set[str] = set()
    merged = merge_tackle_extra_books(adapter, "e1", base, TACKLE_EXTRA_BOOKMAKERS, quota)
    assert merged is not None and merged is not base
    assert [b["key"] for b in merged["bookmakers"]] == ["draftkings", "fliff"]
    assert merged["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] == 1.9  # base kept
    assert len(base["bookmakers"]) == 1
    assert quota == {"x-requests-last"}
    args = adapter.fetch_event_odds_with_bookmakers.call_args.args
    assert args[1] == TACKLE_PROP_MARKET_KEYS and args[2] == TACKLE_EXTRA_BOOKMAKERS


def test_merge_extra_books_without_base_and_on_failure() -> None:
    extra = {"id": "e1", "bookmakers": [_book("fliff", solo.MARKET, 1.9, 1.9, 3.5)]}
    merged = merge_tackle_extra_books(_adapter_with_extra(extra), "e1", None, ("fliff",), set())
    assert merged is not None and merged["id"] == "e1" and len(merged["bookmakers"]) == 1
    assert merge_tackle_extra_books(_adapter_with_extra({}), "e1", None, ("fliff",), set()) is None
    failing = MagicMock(spec=TheOddsApi)
    failing.fetch_event_odds_with_bookmakers.side_effect = httpx.ConnectError("down")
    base: dict[str, Any] = {"bookmakers": []}
    assert merge_tackle_extra_books(failing, "e1", base, ("fliff",), set()) is base


def _b365_prematch() -> dict[str, Any]:
    odds = [
        {"name": "Joe Linebacker", "header": h, "handicap": "3.5", "odds": o}
        for h, o in (("Over", "1.57"), ("Under", "2.32"))
    ]
    return {"results": [{"d_st": {"sp": {"player_tackles": {"odds": odds}}}}]}


def test_bet365_shadow_quotes_never_price_picks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    lines = b365.extract_lines(_b365_prematch())
    assert set(lines) == {"player_solo_tackles"}
    assert lines["player_solo_tackles"]["Joe Linebacker"]["Under"]["3.5"]["bet365"] == 132.0
    # BetsAPI lists bet365 US games with home/away swapped: match on the team pair.
    event = {"home": {"name": "BUF Bills"}, "away": {"name": "KC Chiefs"}, "time": KICK.timestamp()}
    assert b365.match_record(event, [_rec()]) is not None
    far = dict(event, time=(KICK + timedelta(hours=5)).timestamp())
    assert b365.match_record(far, [_rec()]) is None
    assert b365.match_record({"home": {"name": "Nope"}, "away": {}}, [_rec()]) is None
    store = _Store(tmp_path)
    assert b365.record_shadow(store, _rec(), _b365_prematch(), KICK - timedelta(hours=6)) == {
        "player_solo_tackles": "t6"
    }
    q = store.get(f"{solo.PREFIX}/quotes/nfl-g7.json")
    assert q is not None and "t6" in q["bet365"] and "t6" not in q
    assert solo.pricing_snapshot(q) is None  # shadow book is not a pricing source


def test_capture_bet365_props_calls_sink_and_survives_sink_errors() -> None:
    start = datetime.now(UTC) + timedelta(hours=6)
    upcoming = {
        "results": [{"id": "1", "league": {"name": "NFL"}, "time": str(int(start.timestamp()))}],
        "pager": {"per_page": 50, "total": 1},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/upcoming"):
            return httpx.Response(200, json=upcoming)
        return httpx.Response(200, json=_b365_prematch())

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://x")
    raw = MagicMock()
    seen: list[str] = []
    assert capture_bet365_props("t", raw, client=client, sink=lambda e, p, n: seen.append(e["id"]))
    assert seen == ["1"]

    def boom(event: Any, prematch: Any, now: Any) -> None:
        raise RuntimeError("x")

    assert capture_bet365_props("t", raw, client=client, sink=boom) == 1
