import json
from datetime import UTC, datetime

from gbsv_nfl.models.stats_ensemble import calibrated_home_win_prob
from gbsv_nfl.tracking.stats_accuracy import last_run_before, run_time, score, update_tracker

K = datetime(2026, 10, 19, 17, 0, tzinfo=UTC)


def _board(gid: str, margin: float, total: float, p: float) -> bytes:
    game: dict[str, object] = {"game": {"game_id": gid}}
    game["preview"] = {"predicted_margin": margin, "predicted_total": total, "home_win_prob": p}
    return json.dumps({"games": [game]}).encode()


def test_run_selection_is_strictly_pre_kickoff() -> None:
    early = run_time("predictions/model=x/run=20261019T160000Z/board.json")
    at_kickoff = run_time("predictions/model=x/run=20261019T170000Z/board.json")
    assert early is not None and at_kickoff is not None
    runs = [(early, "early"), (at_kickoff, "at_kickoff")]
    assert last_run_before(runs, K) == "early"


def test_score_metrics() -> None:
    rows = [
        {
            "predicted_margin": 3,
            "predicted_total": 44,
            "home_win_prob": 0.6,
            "home_score": 24,
            "away_score": 20,
        },
        {
            "predicted_margin": 2,
            "predicted_total": 40,
            "home_win_prob": 0.55,
            "home_score": 10,
            "away_score": 17,
        },
    ]
    s = score(rows)
    assert s["games"] == 2 and s["winner_pct"] == 0.5
    assert s["margin_mae"] == (1 + 9) / 2 and s["total_mae"] == (0 + 13) / 2
    assert s["brier"] == round((0.4**2 + 0.55**2) / 2, 4)


def test_update_tracker_freezes_pregame_rows_and_publishes() -> None:
    store = {
        "predictions/model=x/run=20261019T160000Z/board.json": _board("g1", 3.0, 44.0, 0.6),
        "predictions/model=x/run=20261019T180000Z/board.json": _board("g1", 9.0, 50.0, 0.9),
    }
    finals = [{"game_id": "g1", "week": 7, "kickoff_utc": K, "home_score": 24, "away_score": 20}]
    out = update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda p: [n for n in store if n.startswith(p)],
        download=store.get,
        upload=store.__setitem__,
    )
    assert out == {"games": 1, "boards_opened": 1, "missing": 0}
    summary = json.loads(store["tracking/stats_accuracy/season=2026/summary.json"])
    assert summary["overall"]["margin_mae"] == 1.0
    # second run reuses the frozen cache and opens no boards
    out2 = update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda p: [],
        download=store.get,
        upload=store.__setitem__,
    )
    assert out2["boards_opened"] == 0 and out2["games"] == 1


def test_calibrated_win_prob_is_less_confident_than_sim() -> None:
    assert 0.49 < calibrated_home_win_prob(0.0) < 0.5
    assert abs(calibrated_home_win_prob(3.0) - 0.586) < 0.01
    assert calibrated_home_win_prob(14.0) < 0.865
