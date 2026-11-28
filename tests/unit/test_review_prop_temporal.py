"""Synthetic point-in-time player-prop history and identity regressions."""

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.props import rec_yds_over as rec
from gbsv_nfl.props import solo_tackles_under as solo
from gbsv_nfl.props import tackles_assists_under as tackles

NOW = datetime(2026, 10, 19, tzinfo=UTC)


def _quotes(player: str, line: float) -> dict[str, Any]:
    return {
        "game_id": "test-game",
        "season": 2026,
        "week": 7,
        "home": "ARI",
        "away": "ATL",
        "kickoff_utc": "2026-10-20T00:00:00+00:00",
        "t24": {
            "snap_utc": NOW.isoformat(),
            "lines": {
                player: {
                    "Over": {str(line): {"draftkings": -110.0}},
                    "Under": {str(line): {"draftkings": -110.0}},
                }
            },
        },
    }


def _receiver_rows() -> list[dict[str, Any]]:
    return [
        {
            "season": 2026,
            "week": week,
            "game_id": f"prior-{week}",
            "targets": 5.0,
            "yds": 30.0,
            "team": "ARI",
            "name": "Review Receiver",
        }
        for week in range(1, 7)
    ]


@pytest.mark.parametrize(
    "week,team,game_id",
    [(7, "ARI", ""), (8, "ARI", "future"), (8, "NYJ", "future-transfer")],
)
def test_receiving_target_or_future_row_cannot_change_prior_projection_or_team(
    week: int, team: str, game_id: str
) -> None:
    quotes = _quotes("Review Receiver", 5.5)
    rows = _receiver_rows()
    before = rec.compute_picks(quotes, {"test-player": rows}, NOW)
    assert len(before) == 1
    assert before[0]["projection"] == 30.0
    later = dict(rows[-1], week=week, team=team, game_id=game_id, yds=300.0)
    assert rec.compute_picks(quotes, {"test-player": [*rows, later]}, NOW) == before


def test_future_receiving_identity_collision_cannot_block_prior_player() -> None:
    quotes = _quotes("Review Receiver", 5.5)
    rows = _receiver_rows()
    before = rec.compute_picks(quotes, {"test-player": rows}, NOW)
    future_namesake = dict(rows[-1], week=8, game_id="other-player-future")
    after = rec.compute_picks(
        quotes, {"test-player": rows, "test-other-player": [future_namesake]}, NOW
    )
    assert len(before) == 1
    assert after == before


def test_future_receiving_row_cannot_satisfy_minimum_prior_games() -> None:
    rows = _receiver_rows()[:5]
    future = dict(rows[-1], week=8, game_id="future")
    assert not rec.compute_picks(
        _quotes("Review Receiver", 5.5), {"test-player": [*rows, future]}, NOW
    )


def _defender_rows() -> list[dict[str, Any]]:
    return [
        {
            "season": 2026,
            "week": week,
            "team": "ARI",
            "name": "Review Defender",
            "solo": 3.0,
            "total": 4.0,
            "espn_id": "test-espn-prior",
        }
        for week in range(1, 7)
    ]


def _future_collisions() -> list[dict[str, Any]]:
    return [
        dict(_defender_rows()[-1], week=8, team=team, solo=20.0, espn_id=f"future-{team}")
        for team in ("ARI", "ATL")
    ]


def test_future_solo_collision_cannot_block_prior_player() -> None:
    quotes = _quotes("Review Defender", 10.5)
    rows = _defender_rows()
    key = rec.norm_name("Review Defender")
    before = solo.compute_picks(quotes, {key: rows}, NOW)
    assert len(before) == 1
    assert solo.compute_picks(quotes, {key: [*rows, *_future_collisions()]}, NOW) == before


def test_tackles_publication_uses_prior_state_identity_and_collision_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    box: dict[str, Any] = {
        "games": {f"prior-{r['week']}": {"week": r["week"], "rows": [r]} for r in _defender_rows()}
    }
    stats = [
        {
            "player_id": "test-gsis-prior",
            "player_display_name": "Review Defender",
            "team": "ARI",
            "week": "6",
        }
    ]
    monkeypatch.setattr(solo, "refresh_season_box_scores", lambda *_a, **_k: box)
    monkeypatch.setattr(tackles, "_load_week_stats", lambda *_a, **_k: stats)
    monkeypatch.setattr(tackles, "load_snap_weeks", lambda *_a, **_k: {})
    quotes = _quotes("Review Defender", 10.5)
    for directory in (tmp_path / "before", tmp_path / "after"):
        rec._Store(directory).put(f"{tackles.PREFIX}/quotes/test-game.json", quotes)
    before = tackles.publish_and_grade(2026, ["test-game"], tmp_path / "before", NOW)
    assert len(before["picks"]) == 1
    pick = before["picks"][0]
    assert (pick["team"], pick["espn_id"], pick["player_id"]) == (
        "ARI",
        "test-espn-prior",
        "test-gsis-prior",
    )
    box["games"]["future"] = {"week": 8, "rows": _future_collisions()}
    stats.append(dict(stats[0], week="8", player_id="test-gsis-future"))
    after = tackles.publish_and_grade(2026, ["test-game"], tmp_path / "after", NOW)
    assert after["picks"] == before["picks"]

    # An existing pending entry missing identity uses the same target-week cutoff.
    store = rec._Store(tmp_path / "after")
    ledger_name = f"{tackles.PREFIX}/ledger_2026.json"
    ledger = store.get(ledger_name)
    assert ledger is not None
    pending = next(iter(ledger["picks"].values()))
    expected = deepcopy(pending)
    for key in ("identity_checked", "team", "espn_id", "player_id"):
        pending.pop(key)
    store.put(ledger_name, ledger)
    backfilled = tackles.publish_and_grade(2026, ["test-game"], tmp_path / "after", NOW)
    assert backfilled["picks"] == [expected]
