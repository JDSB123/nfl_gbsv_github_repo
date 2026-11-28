from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gbsv_nfl.props import rec_yds_over as r


def test_ewma_matches_pandas() -> None:
    pd = pytest.importorskip("pandas")
    vals = [10.0, 50.0, 0.0, 80.0, 33.0]
    assert r.ewma(vals) == pytest.approx(pd.Series(vals).ewm(alpha=0.1).mean().iloc[-1])


def test_median_price_and_prob() -> None:
    assert r.median_price([-110, 110]) == 100
    assert r.median_price([-115, -110, -105]) == pytest.approx(-110)
    assert r.prob_over(50.0, 0.1) > r.prob_over(50.0, 60.5)


def _payload(price: int) -> dict[str, Any]:
    outs = [
        {"name": "Over", "description": "Joe Receiver", "point": 40.5, "price": price},
        {"name": "Under", "description": "Joe Receiver", "point": 40.5, "price": -120},
    ]
    return {
        "bookmakers": [
            {"key": k, "markets": [{"key": r.MARKET, "outcomes": outs}]}
            for k in ("draftkings", "fanduel", "bovada")
        ]
    }


def test_record_publish_grade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    kick = datetime(2026, 10, 18, 17, 0, tzinfo=UTC)
    rec = SimpleNamespace(
        game=SimpleNamespace(
            game_id="2026_07_AAA_KC",
            season=2026,
            week=7,
            scheduled_start_utc=kick,
            home_team_id="KC",
            away_team_id="BUF",
        )
    )
    store = r._Store(tmp_path)
    assert r.record_quotes(store, rec, _payload(-110), kick - timedelta(hours=25)) == "t24"
    assert r.record_quotes(store, rec, _payload(-110), kick - timedelta(hours=24)) == "t24"
    assert r.record_quotes(store, rec, _payload(-140), kick - timedelta(hours=1)) == "close"
    rows = [
        {
            "season": 2026,
            "week": w,
            "game_id": f"g{w}",
            "targets": 6.0,
            "yds": 70.0,
            "team": "KC",
            "name": "Joe Receiver",
        }
        for w in range(1, 7)
    ]
    hist = {"P1": rows}
    monkeypatch.setattr(r, "load_player_history", lambda season, cache: hist)
    out = r.publish_and_grade(2026, ["2026_07_AAA_KC"], tmp_path, now=kick - timedelta(hours=6))
    assert len(out["picks"]) == 1
    pick = out["picks"][0]
    assert pick["side"] == "Over" and pick["line"] == 40.5 and pick["price"] == -110
    assert "bovada" not in pick["books"] and pick["edge"] >= r.EDGE_MIN
    hist["P1"].append(
        {
            "season": 2026,
            "week": 7,
            "game_id": "2026_07_AAA_KC",
            "targets": 5.0,
            "yds": 55.0,
            "team": "KC",
            "name": "Joe Receiver",
        }
    )
    out = r.publish_and_grade(2026, [], tmp_path, now=kick + timedelta(hours=8))
    assert out["tracker"]["won"] == 1
    led = r._Store(tmp_path).get(f"{r.PREFIX}/ledger_2026.json")
    assert led is not None
    graded = next(iter(led["picks"].values()))
    assert graded["status"] == "won" and graded["clv"] > 0


def test_grade_pick_matches_canonical_game_by_season_week() -> None:
    pick: dict[str, Any] = {
        "player_id": "p1",
        "game_id": "nfl-canonical-uuid",
        "season": 2026,
        "week": 6,
        "player": "Joe Receiver",
        "line": 40.5,
        "price": -110,
        "status": "pending",
    }
    hist = {"p1": [{"season": 2026, "week": 6, "game_id": "2026_06_SEA_DEN", "yds": 55.0}]}
    r.grade_pick(pick, hist, None)
    assert pick["status"] == "won" and pick["actual"] == 55.0


def test_rec_yds_dnp_voids_once_team_week_is_final() -> None:
    from gbsv_nfl.props import rec_yds_over as r

    pick: dict[str, Any] = {
        "player_id": "00-0040715",
        "game_id": "nfl-g",
        "season": 2026,
        "week": 6,
        "team": "NYG",
        "line": 9.5,
        "price": -115,
    }
    hist = {"other": [{"season": 2026, "week": 6, "game_id": "x", "team": "NO", "yds": 5.0}]}
    r.grade_pick(pick, hist, None)
    assert "status" not in pick  # NYG not final yet
    hist["mate"] = [{"season": 2026, "week": 6, "game_id": "x", "team": "NYG", "yds": 40.0}]
    r.grade_pick(pick, hist, None)
    assert pick["status"] == "void" and pick["void_reason"].startswith("dnp")
