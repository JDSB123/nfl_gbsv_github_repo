import json
from datetime import UTC, datetime, timedelta

from gbsv_nfl.models.stats_ensemble import calibrated_home_win_prob
from gbsv_nfl.tracking.stats_accuracy import (
    archive_published_board,
    confidence_evidence,
    last_run_before,
    run_time,
    score,
    update_tracker,
)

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


def test_update_tracker_recovers_latest_valid_earlier_board() -> None:
    early = "predictions/model=x/run=20261019T150000Z/board.json"
    nearest = "predictions/model=x/run=20261019T160000Z/board.json"
    at_kickoff = "predictions/model=x/run=20261019T170000Z/board.json"
    store = {
        early: _board("g1", 3.0, 44.0, 0.6),
        nearest: _board("unrelated", 9.0, 55.0, 0.9),
        at_kickoff: _board("g1", 99.0, 99.0, 0.99),
    }
    finals = [{"game_id": "g1", "week": 7, "kickoff_utc": K, "home_score": 24, "away_score": 20}]
    result = update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda prefix: [n for n in store if n.startswith(prefix)],
        download=store.get,
        upload=store.__setitem__,
    )
    assert result["games"] == 1 and result["missing"] == 0
    frozen = json.loads(store["tracking/stats_accuracy/season=2026/pregame_predictions.json"])
    assert frozen["g1"]["predicted_margin"] == 3.0
    assert frozen["g1"]["source_run"] == early
    summary = json.loads(store["tracking/stats_accuracy/season=2026/summary.json"])
    assert summary["coverage"]["scored_games"] == 1
    assert summary["coverage"]["completed_games"] == 1


def test_update_tracker_never_invents_missing_pregame_forecast() -> None:
    store = {
        "predictions/model=x/run=20261019T160000Z/board.json": _board(
            "unrelated", 1.0, 40.0, 0.5
        )
    }
    finals = [{"game_id": "g1", "week": 7, "kickoff_utc": K, "home_score": 24, "away_score": 20}]
    result = update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda prefix: [n for n in store if n.startswith(prefix)],
        download=store.get,
        upload=store.__setitem__,
    )
    assert result["games"] == 0 and result["missing"] == 1
    summary = json.loads(store["tracking/stats_accuracy/season=2026/summary.json"])
    assert summary["coverage"]["missing_games"] == 1


def test_update_tracker_skips_malformed_archives() -> None:
    good = "predictions/model=x/run=20261019T150000Z/board.json"
    broken = "predictions/model=x/run=20261019T160000Z/board.json"
    store = {good: _board("g1", 3.0, 44.0, 0.6), broken: b"{bad-json"}
    finals = [{"game_id": "g1", "week": 7, "kickoff_utc": K, "home_score": 24, "away_score": 20}]
    result = update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda prefix: [n for n in store if n.startswith(prefix)],
        download=store.get,
        upload=store.__setitem__,
    )
    assert result["games"] == 1
    assert result["boards_opened"] == 2


def test_compact_archive_only_captures_actually_pregame_publication() -> None:
    published = K - timedelta(minutes=10)
    store: dict[str, bytes] = {}
    board = {
        "season": 2026,
        "generated_at_utc": (published - timedelta(minutes=2)).isoformat(),
        "coefficient_version": "v1",
        "games": [
            {
                "game": {"game_id": gid, "kickoff_utc": kickoff.isoformat()},
                "preview": {"predicted_margin": 3.0, "predicted_total": 44.0, "home_win_prob": 0.6},
            }
            for gid, kickoff in [
                ("g1", K),
                ("already_started", published),
                ("far", K + timedelta(days=2)),
            ]
        ],
    }
    assert archive_published_board(board, store.__setitem__, published_at=published) == 1
    finals = [{"game_id": "g1", "week": 7, "kickoff_utc": K, "home_score": 24, "away_score": 20}]
    result = update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda prefix: [n for n in store if n.startswith(prefix)],
        download=store.get,
        upload=store.__setitem__,
    )
    assert result["games"] == 1
    summary = json.loads(store["tracking/stats_accuracy/season=2026/summary.json"])
    assert summary["overall"]["verified_publication_games"] == 1
    assert summary["overall"]["probability_games"] == 1
    assert summary["overall"]["log_loss"] is not None


def test_tied_outcome_does_not_count_as_correct_away_winner() -> None:
    result = score([{
        "predicted_margin": -2.0,
        "predicted_total": 40.0,
        "home_win_prob": 0.45,
        "home_score": 20,
        "away_score": 20,
    }])
    assert result["winner_pct"] is None
    assert result["tied_games"] == 1
    assert result["probability_games"] == 1


def test_period_accuracy_preserves_stats_only_probabilities_and_missing_actuals() -> None:
    published = K - timedelta(minutes=10)
    store: dict[str, bytes] = {}
    board = {
        "season": 2026,
        "generated_at_utc": (published - timedelta(minutes=2)).isoformat(),
        "games": [{
            "game": {"game_id": "g1", "kickoff_utc": K.isoformat()},
            "preview": {
                "predicted_margin": 3.0,
                "predicted_total": 44.0,
                "home_win_prob": 0.6,
                "segments": {
                    "1H": {
                        "predicted_margin": 2.0,
                        "predicted_total": 21.0,
                        "stats_home_win_prob": 0.6,
                        "home_win_prob": 0.95,
                    },
                    "1Q": {
                        "predicted_margin": 1.0,
                        "predicted_total": 10.0,
                        "stats_home_win_prob": 0.55,
                    },
                },
            },
        }],
    }
    assert archive_published_board(board, store.__setitem__, published_at=published) == 1
    finals = [{
        "game_id": "g1",
        "week": 7,
        "kickoff_utc": K,
        "home_score": 24,
        "away_score": 20,
        "period_scores": {"1H": {"home_score": 14, "away_score": 7}},
    }]
    update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda prefix: [n for n in store if n.startswith(prefix)],
        download=store.get,
        upload=store.__setitem__,
    )
    summary = json.loads(store["tracking/stats_accuracy/season=2026/summary.json"])
    half = summary["period_accuracy"]["1H"]
    quarter = summary["period_accuracy"]["1Q"]
    assert half["overall"]["margin_mae"] == 5.0
    assert half["overall"]["brier"] == 0.16
    assert half["overall"]["verified_publication_games"] == 1
    assert quarter["missing_period_outcome"] == 1
    assert quarter["overall"]["games"] == 0


def test_confidence_evidence_never_pools_releases_or_uncertified_predictions() -> None:
    base = {
        "predicted_margin": 3.0,
        "predicted_total": 44.0,
        "home_win_prob": 0.65,
        "home_score": 24,
        "away_score": 20,
        "model_id": "stats",
        "coefficient_version": 0,
        "source_revision": "a" * 40,
        "probability_method": "normal",
        "publication_verified": True,
        "market_inputs_used": False,
    }
    result = confidence_evidence([
        base,
        {**base, "source_revision": "b" * 40},
        {**base, "market_inputs_used": None},
        {**base, "publication_verified": False},
    ])
    assert result["reliability_grade"] is None
    assert result["verified_publication"]["games"] == 3
    assert result["excluded_missing_or_uncertified_provenance"] == 1
    assert result["legacy_or_unverified_games"] == 1
    assert len(result["cohorts"]) == 2
    assert all(c["metrics"]["games"] == 1 for c in result["cohorts"])
    metrics = result["cohorts"][0]["metrics"]
    assert metrics["brier"] == 0.1225
    assert metrics["brier_skill_vs_50pct"] == 0.51
    assert metrics["expected_calibration_error"] == 0.35
    assert metrics["calibration"][0]["decisive_hit_rate_wilson95"] == [0.2065, 1.0]


def test_verified_archive_keeps_model_and_probability_provenance() -> None:
    published = K - timedelta(minutes=10)
    store: dict[str, bytes] = {}
    board = {
        "season": 2026,
        "generated_at_utc": (published - timedelta(minutes=2)).isoformat(),
        "coefficient_version": 0,
        "release": {"status": "VERIFIED", "source_revision": "a" * 40},
        "games": [{
            "game": {"game_id": "g1", "kickoff_utc": K.isoformat()},
            "preview": {
                "model_id": "stats",
                "predicted_margin": 3.0,
                "predicted_total": 44.0,
                "home_win_prob": 0.6,
                "home_win_prob_method": "normal",
                "market_inputs_used": False,
                "segments": {
                    "1H": {
                        "model_id": "half",
                        "predicted_margin": 2.0,
                        "predicted_total": 21.0,
                        "stats_home_win_prob": 0.6,
                        "stats_win_prob_method": "period_normal",
                    },
                },
            },
        }],
    }
    assert archive_published_board(board, store.__setitem__, published_at=published) == 1
    finals = [{
        "game_id": "g1",
        "week": 7,
        "kickoff_utc": K,
        "home_score": 24,
        "away_score": 20,
        "period_scores": {"1H": {"home_score": 14, "away_score": 7}},
    }]
    update_tracker(
        season=2026,
        finals=finals,
        list_names=lambda prefix: [n for n in store if n.startswith(prefix)],
        download=store.get,
        upload=store.__setitem__,
    )
    summary = json.loads(store["tracking/stats_accuracy/season=2026/summary.json"])
    cohorts = summary["confidence_evidence"]["cohorts"]
    assert cohorts[0]["source_revision"] == "a" * 40
    half = summary["period_accuracy"]["1H"]["confidence_evidence"]["cohorts"]
    assert half[0]["model_id"] == "half"
    assert half[0]["probability_method"] == "period_normal"


def test_ties_do_not_inflate_decisive_confidence_sample() -> None:
    metrics = score([{
        "predicted_margin": 2.0,
        "predicted_total": 40.0,
        "home_win_prob": 0.65,
        "home_score": 20,
        "away_score": 20,
    }])
    assert metrics["calibration"][0]["actual"] == 0.5
    assert metrics["calibration"][0]["decisive_games"] == 0
    assert metrics["calibration"][0]["decisive_hit_rate_wilson95"] is None
