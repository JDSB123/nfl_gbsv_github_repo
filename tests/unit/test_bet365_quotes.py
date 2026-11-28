from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gbsv_nfl.props import bet365_quotes as bq
from gbsv_nfl.props.rec_yds_over import _Store

KICK = datetime(2026, 10, 18, 17, 0, tzinfo=UTC)

PREMATCH: dict[str, Any] = {
    "results": [
        {
            "FI": "1",
            "receiving": {
                "sp": {
                    "receiving_yards": {
                        "odds": [
                            {"name": "Sam LaPorta", "header": "40", "odds": "1.80"},
                            {"name": "Sam LaPorta", "header": "60", "odds": "3.00"},
                        ]
                    },
                    "receiving_yards_o_u": {
                        "odds": [
                            {
                                "name": "Sam LaPorta",
                                "header": "Over",
                                "handicap": "49.5",
                                "odds": "1.91",
                            },
                            {
                                "name": "Sam LaPorta",
                                "header": "Under",
                                "handicap": "49.5",
                                "odds": "1.91",
                            },
                        ]
                    },
                }
            },
            "d_st": {
                "sp": {
                    "to_record_a_sack": {
                        "odds": [{"name": "Aidan Hutchinson", "header": "Yes", "odds": "2.50"}]
                    },
                    "player_tackles": {
                        "odds": [
                            {
                                "name": "Jack Campbell",
                                "header": "Under",
                                "handicap": "5.5",
                                "odds": "1.83",
                            }
                        ]
                    },
                }
            },
            "td_scorer": {
                "sp": {
                    "touchdown_scorers": {
                        "odds": [
                            {"name": "Jahmyr Gibbs", "header": "First", "odds": "4.00"},
                            {"name": "Jahmyr Gibbs", "header": "Anytime", "odds": "1.50"},
                        ]
                    }
                }
            },
        }
    ]
}


def test_extract_ladders_ou_yes_and_td() -> None:
    lines = bq.extract_player_props(PREMATCH)
    rec = lines["player_reception_yds"]["Sam LaPorta"]
    assert rec["Over"]["39.5"] == {"bet365": -125, "kind": "ladder"}
    assert rec["Over"]["59.5"]["kind"] == "ladder"
    assert rec["Over"]["49.5"]["kind"] == "ou" and rec["Under"]["49.5"]["kind"] == "ou"
    assert lines["player_sacks"]["Aidan Hutchinson"]["Over"]["0.5"]["kind"] == "yes"
    assert lines["player_solo_tackles"]["Jack Campbell"]["Under"]["5.5"]["bet365"] < 0
    td = lines["player_anytime_td"]["Jahmyr Gibbs"]["Over"]
    assert list(td) == ["0.5"] and td["0.5"]["bet365"] == -200  # First-scorer column ignored


def _record() -> Any:
    game = SimpleNamespace(
        game_id="2026_07_DET_KC",
        season=2026,
        week=7,
        scheduled_start_utc=KICK,
        home_team_id="KC",
        away_team_id="DET",
    )
    return SimpleNamespace(game=game)


def test_record_quotes_slots_and_capture_log(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    store = _Store(tmp_path)
    rec = _record()
    assert bq.record_quotes(store, rec, PREMATCH, KICK - timedelta(hours=24)) == "t24"
    assert bq.record_quotes(store, rec, PREMATCH, KICK - timedelta(hours=6)) == "t6"
    assert bq.record_quotes(store, rec, PREMATCH, KICK - timedelta(hours=1)) == "close"
    assert bq.record_quotes(store, rec, PREMATCH, KICK + timedelta(minutes=5)) is None
    doc = store.get("props/bet365/quotes/2026_07_DET_KC.json")
    assert doc is not None
    assert {"t24", "t6", "close"} <= set(doc) and len(doc["captures"]) == 3
    assert "player_reception_yds" in doc["close"]["lines"]


def test_quotes_sink_matches_swapped_teams(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    store = _Store(tmp_path)
    event = {
        "home": {"name": "DET Lions"},
        "away": {"name": "KC Chiefs"},
        "time": str(int(KICK.timestamp())),
    }
    bq.quotes_sink([_record()], store)(event, PREMATCH, KICK - timedelta(hours=2))
    assert store.get("props/bet365/quotes/2026_07_DET_KC.json") is not None


def test_close_window_and_fan_out() -> None:
    from gbsv_nfl.ingestion.scheduled_odds import _fan_out, _in_close_window

    now = KICK - timedelta(hours=2)
    assert _in_close_window([_record()], now)
    assert not _in_close_window([_record()], KICK - timedelta(hours=10))
    seen: list[int] = []

    def boom(*_: Any) -> None:
        raise RuntimeError

    _fan_out(boom, lambda *_: seen.append(1))({}, {}, now)
    assert seen == [1]
