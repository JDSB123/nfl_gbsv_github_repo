from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gbsv_nfl.props import solo_tackles_under as s
from gbsv_nfl.props.rec_yds_over import _Store


def _payload(over: float, under: float) -> dict[str, Any]:
    outs = [
        {"name": "Over", "description": "Joe Linebacker", "point": 6.5, "price": over},
        {"name": "Under", "description": "Joe Linebacker", "point": 6.5, "price": under},
    ]
    return {
        "bookmakers": [
            {"key": k, "markets": [{"key": s.MARKET, "outcomes": outs}]}
            for k in ("draftkings", "fanduel", "bovada")
        ]
    }


def _box(week: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"games": {"e1": {"week": week, "teams": ["BUF", "KC"], "rows": rows}}}


def test_publish_under_freeze_grade_and_dnp_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    monkeypatch.setattr(s, "_seed_rows", lambda: [])
    kick = datetime(2026, 10, 18, 17, 0, tzinfo=UTC)
    rec = SimpleNamespace(
        game=SimpleNamespace(
            game_id="nfl-g7",
            season=2026,
            week=7,
            scheduled_start_utc=kick,
            home_team_id="KC",
            away_team_id="BUF",
        )
    )
    store = _Store(tmp_path)
    # Odds API returns decimal odds; they must be stored as American (real juice).
    assert s.record_quotes(store, rec, _payload(1.87, 1.95), kick - timedelta(hours=24)) == "t24"
    assert s.record_quotes(store, rec, _payload(1.80, 2.02), kick - timedelta(hours=1)) == "close"
    q = store.get(f"{s.PREFIX}/quotes/nfl-g7.json")
    assert q is not None
    assert q["t24"]["lines"]["Joe Linebacker"]["Under"]["6.5"]["draftkings"] == pytest.approx(
        -105.3, abs=0.1
    )
    history = [
        {"season": 2026, "week": w, "team": "KC", "name": "Joe Linebacker", "solo": 3.0}
        for w in range(1, 7)
    ]
    box = _box(6, history)
    monkeypatch.setattr(s, "refresh_season_box_scores", lambda *a, **k: box)
    out = s.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=kick - timedelta(hours=23))
    (pick,) = out["picks"]
    assert pick["side"] == "Under" and pick["line"] == 6.5
    assert pick["price"] == pytest.approx(-105.3, abs=0.1)
    assert pick["edge"] >= s.EDGE_MIN and pick["implied_prob"] > 0.5
    # Frozen: a later run with different quotes does not reprice.
    s.record_quotes(store, rec, _payload(1.5, 2.6), kick - timedelta(hours=23.5))
    again = s.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=kick - timedelta(hours=22))
    assert again["picks"][0]["price"] == pick["price"]
    # Graded on the official box score with CLV.
    box["games"]["e2"] = {
        "week": 7,
        "teams": ["BUF", "KC"],
        "rows": [{"season": 2026, "week": 7, "team": "KC", "name": "Joe Linebacker", "solo": 4}],
    }
    done = s.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=kick + timedelta(hours=6))
    graded = done["picks"][0]
    assert graded["status"] == "won" and graded["actual"] == 4
    open_no_vig = (1 / 1.95) / (1 / 1.95 + 1 / 1.87)
    close_no_vig = (1 / 2.02) / (1 / 2.02 + 1 / 1.80)
    assert graded["clv"] == pytest.approx(close_no_vig - open_no_vig, abs=1e-4)
    assert graded["clv_book"] == graded["best_book"]
    assert graded["clv_unavailable_reason"] is None
    assert done["tracker"]["graded"] == 1


def test_dnp_is_void() -> None:
    pick = {"player": "Joe Linebacker", "team": "KC", "week": 7, "line": 4.5, "price": -110}
    s.grade_pick(pick, _box(7, [{"name": "Someone Else", "solo": 2}]), None)
    assert pick["status"] == "void"
    pending = {"player": "Joe Linebacker", "team": "KC", "week": 8, "line": 4.5, "price": -110}
    s.grade_pick(pending, _box(7, []), None)
    assert "status" not in pending


def test_parse_box_score_maps_espn_team() -> None:
    box = {
        "players": [
            {
                "team": {"abbreviation": "WSH"},
                "statistics": [
                    {
                        "name": "defensive",
                        "keys": ["totalTackles", "soloTackles"],
                        "athletes": [
                            {"athlete": {"displayName": "A B"}, "stats": ["5", "3"]},
                            {"athlete": {"displayName": "C D"}, "stats": ["1", "--"]},
                        ],
                    }
                ],
            }
        ]
    }
    rows = s.parse_box_score(box, 2026, 3)
    assert rows == [
        {"season": 2026, "week": 3, "team": "WAS", "name": "A B", "solo": 3.0, "total": 5.0}
    ]


def test_ratio_quantiles_and_seed_load() -> None:
    q = s.ratio_quantiles()
    assert len(q) == 2001 and q[0] <= q[1000] <= q[-1]
    assert s.prob_over(5.0, 0.5) > s.prob_over(5.0, 8.5)
    seed = s._seed_rows()
    assert seed and {r["season"] for r in seed} >= {2021, 2025}


def test_espn_weeks_include_playoffs() -> None:
    post = [w for w in s.ESPN_WEEKS if w[0] == 3]
    assert post == [(3, 1, 19), (3, 2, 20), (3, 3, 21), (3, 5, 22)]


def test_name_collision_and_fliff_excluded() -> None:
    from gbsv_nfl.props import solo_tackles_under as s

    rows = [
        {"season": 2026, "week": 1, "team": "LAR", "name": "Byron Young", "solo": 2.0},
        {"season": 2026, "week": 1, "team": "PHI", "name": "Byron Young", "solo": 1.0},
    ]
    assert s.is_ambiguous(rows) and not s.is_ambiguous(rows[:1])
    assert "fliff" not in s.BOOKS and "fliff" in s.EXCLUDED_BOOKS


def test_projection_median_explains_under_above_mean() -> None:
    from gbsv_nfl.props import solo_tackles_under as s

    # Akeem Davis-Gaither 2026-10-18: EWMA 3.631 vs 3.5 Under; P(over) < 0.5 at the price.
    assert s.prob_over(3.631, 3.5) < 0.5
    assert s.projection_median(3.631) < 3.631
