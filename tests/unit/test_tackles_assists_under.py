from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gbsv_nfl.props import solo_tackles_under as solo
from gbsv_nfl.props import tackles_assists_under as t
from gbsv_nfl.props.rec_yds_over import _Store


def _payload(over: float, under: float, point: float = 7.5) -> dict[str, Any]:
    outs = [
        {"name": "Over", "description": "Joe Linebacker", "point": point, "price": over},
        {"name": "Under", "description": "Joe Linebacker", "point": point, "price": under},
    ]
    return {
        "bookmakers": [
            {"key": k, "markets": [{"key": t.MARKET, "outcomes": outs}]}
            for k in ("draftkings", "fanduel", "pinnacle")
        ]
    }


def test_probs_and_pricing() -> None:
    po, pu = t.probs(3.0, 5.5)
    assert pu > po and po + pu == pytest.approx(1.0)
    sides: dict[str, dict[str, dict[str, float]]] = {
        "Over": {"6.5": {"draftkings": -150.0}, "7.5": {"draftkings": -110, "fanduel": -105}},
        "Under": {"6.5": {"draftkings": 120.0}, "7.5": {"draftkings": -110, "fanduel": -115}},
    }
    priced = t.price_player(sides)
    assert priced is not None and priced["line"] == 7.5
    assert priced["imp_under"] == pytest.approx((0.5238 + 0.5349) / 2, abs=1e-3)


def test_state_update_matches_recursive_ewma() -> None:
    st: t.State = {}
    for y in (4.0, 0.0, 10.0):
        t.update(st, "k", y)
    assert st["k"][0] == pytest.approx((4 * 0.8 + 0) * 0.8 + 10 * 0.2)
    assert st["k"][1] == 3 and st["k"][2] is True


def test_publish_freeze_grade_zero_and_dnp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    monkeypatch.setattr(t, "seed_state", lambda: {})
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
    assert t.record_quotes(store, rec, _payload(1.87, 1.95), kick - timedelta(hours=24)) == "t24"
    assert t.record_quotes(store, rec, _payload(1.80, 2.02), kick - timedelta(hours=1)) == "close"
    row = {"season": 2026, "team": "KC", "name": "Joe Linebacker", "solo": 2.0, "total": 3.0}
    box = {
        "games": {
            f"e{w}": {"week": w, "teams": ["BUF", "KC"], "rows": [dict(row, week=w)]}
            for w in range(1, 7)
        }
    }
    snaps = {w: {"joelinebacker"} for w in range(1, 7)}
    monkeypatch.setattr(solo, "refresh_season_box_scores", lambda *a, **k: box)
    monkeypatch.setattr(t, "load_snap_weeks", lambda *a, **k: snaps)
    stats = [
        {
            "player_id": "00-0099999",
            "player_display_name": "Joe Linebacker",
            "team": "KC",
            "week": "6",
        }
    ]
    monkeypatch.setattr(t, "_load_week_stats", lambda *a, **k: stats)
    out = t.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=kick - timedelta(hours=23))
    (pick,) = out["picks"]
    assert pick["team"] == "KC" and pick["player_id"] == "00-0099999"
    assert pick["projection_median"] <= pick["projection"] + 1
    assert pick["side"] == "Under" and pick["line"] == 7.5 and pick["edge"] >= t.EDGE_MIN
    assert pick["implied_prob"] == pytest.approx(1 / 1.95, abs=2e-3)
    # frozen
    t.record_quotes(store, rec, _payload(1.4, 3.0), kick - timedelta(hours=23.5))
    again = t.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=kick - timedelta(hours=22))
    assert again["picks"][0]["implied_prob"] == pick["implied_prob"]
    # week 7 final: player played (snaps) but absent from the ESPN table -> 0 tackles -> won
    box["games"]["e7"] = {"week": 7, "teams": ["BUF", "KC"], "rows": []}
    snaps[7] = {"joelinebacker"}
    done = t.publish_and_grade(2026, ["nfl-g7"], tmp_path, now=kick + timedelta(hours=6))
    g = done["picks"][0]
    assert g["status"] == "won" and g["actual"] == 0.0
    open_no_vig = (1 / 1.95) / (1 / 1.95 + 1 / 1.87)
    close_no_vig = (1 / 2.02) / (1 / 2.02 + 1 / 1.80)
    assert g["clv"] == pytest.approx(close_no_vig - open_no_vig, abs=1e-4)
    assert g["clv_book"] == g["best_book"]
    assert g["clv_unavailable_reason"] is None


def test_dnp_void_and_wait_for_snaps() -> None:
    pick: dict[str, Any] = {"player": "Joe Linebacker", "week": 7, "line": 6.5, "implied_prob": 0.5}
    box = {"games": {"e": {"week": 7, "teams": ["KC", "BUF"], "rows": []}}}
    t.grade_pick(pick, box, {}, None)
    assert "status" not in pick  # snap counts not published yet
    t.grade_pick(pick, box, {7: {"someoneelse"}}, None)
    assert pick["status"] == "void"


def test_seed_and_pool_load() -> None:
    assert len(t.seed_state()) > 1000
    pp, py = t.pool()
    assert len(pp) == len(py) > 100000 and pp == sorted(pp)


def test_ambiguous_names_and_fliff_ignored() -> None:
    from gbsv_nfl.props import tackles_assists_under as t

    box = {
        "games": {
            "1": {"week": 3, "rows": [{"name": "Byron Young", "team": "LAR", "total": 4}]},
            "2": {"week": 3, "rows": [{"name": "Byron Young", "team": "PHI", "total": 2}]},
        }
    }
    assert t.ambiguous_names(box) == frozenset({t.nk("Byron Young")})
    sides = {
        "Over": {"5.5": {"fliff": 100.0, "draftkings": -110.0}},
        "Under": {"5.5": {"fliff": 100.0, "draftkings": -110.0}},
    }
    priced = t.price_player(sides)
    assert priced is not None and priced["imp_over"] == pytest.approx(110 / 210)


def test_under_with_mean_above_line_is_probability_not_side_bug() -> None:
    # Jarvis Brownlee 2026-10-18: EWMA 3.728 vs line 3.5. Counts are right-skewed, so the
    # median outcome of comparable projections is below the line and P(under) > 0.5.
    po, pu = t.probs(3.728, 3.5)
    assert pu > 0.5 > po
    assert t.outcome_median(3.728) < 3.5


def test_identity_backfill_on_existing_pending_pick() -> None:
    box = {
        "games": {
            "e": {
                "week": 6,
                "teams": ["DAL", "GB"],
                "rows": [{"name": "DaRon Bland", "team": "DAL", "espn_id": "4360174"}],
            }
        }
    }
    ids = t.player_identities(2026, box, None)
    pick: dict[str, Any] = {"player": "DaRon Bland"}
    t.enrich_identity(pick, ids, {"DAL", "GB"})
    assert pick == {"player": "DaRon Bland", "team": "DAL", "espn_id": "4360174"}
    other: dict[str, Any] = {"player": "DaRon Bland"}
    t.enrich_identity(other, ids, {"KC", "BUF"})  # team not in this game -> no identity
    assert "team" not in other
