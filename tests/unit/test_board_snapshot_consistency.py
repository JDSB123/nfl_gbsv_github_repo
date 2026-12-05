"""Readiness and the pick card must certify and serve the same published board.

TEST_ONLY boards and observations; nothing here is production data.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import azure.functions as func
import pytest

import function_app as fa
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, OddsObservation
from gbsv_nfl.evaluation import picks
from gbsv_nfl.evaluation import readiness_strict as rs
from gbsv_nfl.evaluation.picks import build_today_pick_card
from gbsv_nfl.evaluation.readiness_strict import ReadinessThresholds, evaluate_readiness
from gbsv_nfl.evaluation.stats_card_source import (
    BOARD_SNAPSHOT_MISMATCH,
    BoardSnapshot,
    board_identity,
    board_joint_features,
    board_snapshot_mismatch,
    load_board_snapshot,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observations import ObservationStore

STATS_MODEL = "stats_ensemble_v5_joint"


def _board(run_id: str, generated: datetime, *, joint: Any = None) -> dict[str, Any]:
    """TEST_ONLY published board: one stats-projected game (FG + 1H + 1Q)."""
    segments = {
        seg: {
            "model_id": "stats_segment_test_only",
            "predicted_home_score": home,
            "predicted_away_score": away,
        }
        for seg, home, away in (("1H", 13.0, 10.0), ("1Q", 6.0, 4.0))
    }
    prediction: dict[str, Any] = {"model_id": STATS_MODEL, "market_inputs_used": False}
    if joint is not None:
        prediction["components"] = {"joint": joint}
    return {
        "primary_output": STATS_MODEL,
        "run_id": run_id,
        "generated_at_utc": generated.isoformat(),
        "board_sha256": f"test-only-sha-{run_id}",
        "game_count": 1,
        "games": [
            {
                "game": {"game_id": "g1"},
                "prediction": prediction,
                "preview": {
                    "model_id": STATS_MODEL,
                    "predicted_home_score": 27.0,
                    "predicted_away_score": 21.0,
                    "market_inputs_used": False,
                    "segments": segments,
                },
            }
        ],
    }


def _write(data_dir: Path, board: dict[str, Any]) -> None:
    path = data_dir / "predictions" / "latest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(board), encoding="utf-8")


def _observation(now: datetime) -> OddsObservation:
    return OddsObservation(
        observation_id="snapshot-o1",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="event-g1",
        bookmaker="book",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        side="IND",
        line=None,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=1 / 1.91,
        provider_timestamp_utc=now,
        ingested_at_utc=now,
        is_live=False,
        raw_payload_ref="raw/test",
    )


def _thresholds(*_: Any) -> ReadinessThresholds:
    return ReadinessThresholds(
        min_games_covered_today=1,
        min_full_15_groups_today=0,
        max_observation_age_hours=8,
        max_prediction_age_hours=24,
        min_rows_per_required_target=1,
        min_distinct_games_per_required_target=1,
    )


def _record(kickoff: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id="g1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=kickoff,
        home_team_id="IND",
        away_team_id="BAL",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 9, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 9, 1, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


# --------------------------------------------------------------------------- helpers


def test_board_snapshot_mismatch_fails_closed() -> None:
    now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    x, y = board_identity(_board("X", now)), board_identity(_board("Y", now))
    same = board_snapshot_mismatch(
        {"board": {"identity": x}}, {"source_artifacts": {"board_identity": dict(x)}}
    )
    assert same is None
    differ = board_snapshot_mismatch(
        {"board": {"identity": x}}, {"source_artifacts": {"board_identity": y}}
    )
    assert differ is not None and differ.startswith(BOARD_SNAPSHOT_MISMATCH)
    assert "'X'" in differ and "'Y'" in differ
    # Same run id but a different build is still a different board.
    rebuilt = {**x, "generated_at_utc": (now + timedelta(minutes=5)).isoformat()}
    assert board_snapshot_mismatch(
        {"board": {"identity": x}}, {"source_artifacts": {"board_identity": rebuilt}}
    )
    # A side that does not say which board it used cannot support READY.
    assert board_snapshot_mismatch({}, {"source_artifacts": {"board_identity": x}})
    assert board_snapshot_mismatch({"board": {"identity": x}}, {})
    assert board_snapshot_mismatch(None, None)


def test_incomplete_board_identities_never_match() -> None:
    """Empty, all-null or timestamp-only identities cannot name one board, even when equal."""
    now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    full = board_identity(_board("X", now))
    no_hash = {**full, "board_sha256": None}
    incomplete: list[dict[str, Any]] = [
        {},
        {"run_id": None, "generated_at_utc": None, "board_sha256": None},
        {"run_id": None, "generated_at_utc": now.isoformat(), "board_sha256": None},
        {"run_id": "X", "generated_at_utc": "", "board_sha256": None},
        {"run_id": 7, "generated_at_utc": now.isoformat(), "board_sha256": None},
    ]
    for ident in incomplete:
        reason = board_snapshot_mismatch(
            {"board": {"identity": ident}},
            {"source_artifacts": {"board_identity": dict(ident)}},
        )
        assert reason is not None and "incomplete" in reason, ident
    # The checksum is optional: run_id + generated_at_utc are enough to match.
    assert (
        board_snapshot_mismatch(
            {"board": {"identity": no_hash}},
            {"source_artifacts": {"board_identity": dict(no_hash)}},
        )
        is None
    )
    # One incomplete side fails closed against a complete one.
    assert board_snapshot_mismatch(
        {"board": {"identity": full}},
        {"source_artifacts": {"board_identity": incomplete[2]}},
    )


def test_load_board_snapshot_reads_once_and_never_raises(tmp_path: Path) -> None:
    now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    _write(tmp_path, _board("X", now))
    snapshot = load_board_snapshot(tmp_path)
    assert snapshot.load_error is None
    assert snapshot.identity == {
        "run_id": "X",
        "generated_at_utc": now.isoformat(),
        "board_sha256": "test-only-sha-X",
    }
    with patch("gbsv_nfl.storage.blob_sync.open_container", return_value=None):
        missing = load_board_snapshot(cast(Path, str(tmp_path / "absent")))
    assert missing.board == {} and missing.load_error


# ------------------------------------------------------------------ readiness / card


def test_readiness_certifies_the_passed_snapshot_without_reloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write(tmp_path, _board("Y-on-disk", now))
    snapshot = BoardSnapshot(_board("X", now))

    def no_reload(_: Path) -> BoardSnapshot:
        raise AssertionError("readiness must not reload the board when given a snapshot")

    monkeypatch.setattr(rs, "load_board_snapshot", no_reload)
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds(), board=snapshot)

    assert report.ready is True
    assert report.evidence["board"]["run_id"] == "X"
    assert report.evidence["board"]["identity"] == snapshot.identity


def test_readiness_without_snapshot_loads_and_publishes_identity(tmp_path: Path) -> None:
    now = datetime(2026, 9, 21, 18, 0, tzinfo=UTC)
    ObservationStore(tmp_path).persist((_observation(now),))
    _write(tmp_path, _board("X", now))
    report = evaluate_readiness(tmp_path, now_utc=now, thresholds=_thresholds())
    assert report.ready is True
    assert report.evidence["board"]["identity"]["run_id"] == "X"


@pytest.mark.stats_source
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_card_is_built_from_the_passed_snapshot_and_does_not_mutate_it(
    mock_schedules: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
    mock_schedules.return_value.fetch.return_value.records = (_record(now + timedelta(hours=2)),)
    _write(tmp_path, _board("Y-on-disk", now))
    board = _board("X", now, joint={"model_id": "joint_test_only", "features": {"elo": 1.5}})
    before = json.dumps(board, sort_keys=True)

    def no_reload(_: Path) -> dict[str, Any]:
        raise AssertionError("the card must not reload the board when given a snapshot")

    monkeypatch.setattr(picks, "_load_board", no_reload)
    snapshot = BoardSnapshot(board)
    payload = build_today_pick_card(
        tmp_path, season=2026, now_utc=now, lookahead_hours=24, observations=(), board=snapshot
    ).payload

    sources = payload["source_artifacts"]
    assert sources["board_run_id"] == "X"
    assert sources["board_identity"] == snapshot.identity
    assert sources["board_status"] == "SERVED"
    # Shared across snapshot horizons, so a card build must leave it untouched.
    assert json.dumps(board, sort_keys=True) == before


# ----------------------------------------------------------------------- function_app


@pytest.fixture
def hosted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """TEST_ONLY hosted environment: local data dir, fresh observation, board X."""
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("GBSV_NFL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("STORE_BACKEND", "sqlite")
    monkeypatch.delenv("GBSV_NFL_UNLOCK_STAKING", raising=False)
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    monkeypatch.setattr(fa, "open_container", lambda: None)
    monkeypatch.setattr(fa, "_hydrate_cloud_data", lambda *a, **k: None)
    monkeypatch.setattr(fa, "_hydrate_cloud_data_cached", lambda *a, **k: None)
    monkeypatch.setattr(fa, "_hosted_readiness_thresholds", _thresholds)
    schedules = patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
    mock_schedules = schedules.start()
    mock_schedules.return_value.fetch.return_value.records = ()
    now = datetime.now(UTC) - timedelta(minutes=1)
    ObservationStore(data_dir).persist((_observation(now),))
    _write(data_dir, _board("X", now))
    yield data_dir
    schedules.stop()


def _request() -> func.HttpRequest:
    return func.HttpRequest(method="GET", url="/picks/today", body=b"", params={"season": "2026"})


def _refresh_after_readiness(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> list[Any]:
    """Run the real readiness, then publish board Y (a refresh before the card build)."""
    real = evaluate_readiness
    seen: list[Any] = []

    def readiness_then_refresh(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("board"))
        report = real(*args, **kwargs)
        _write(data_dir, _board("Y", datetime.now(UTC)))
        return report

    monkeypatch.setattr(fa, "evaluate_readiness", readiness_then_refresh)
    return seen


@pytest.mark.parametrize("dashboard_safe", [False, True])
def test_refresh_between_readiness_and_card_serves_the_certified_board(
    hosted: Path, monkeypatch: pytest.MonkeyPatch, dashboard_safe: bool
) -> None:
    seen = _refresh_after_readiness(monkeypatch, hosted)
    loads: list[int] = []
    real_load = load_board_snapshot

    def counting_load(data_dir: Path) -> BoardSnapshot:
        loads.append(1)
        return real_load(data_dir)

    monkeypatch.setattr(fa, "load_board_snapshot", counting_load)
    response = fa._picks_response_uncached(_request(), dashboard_safe=dashboard_safe, season=2026)
    body = json.loads(response.get_body())

    assert response.status_code == 200
    assert body["serving_status"] == "READY"
    assert body["source_artifacts"]["board_run_id"] == "X"  # never the refreshed Y
    assert len(loads) == 1 and isinstance(seen[0], BoardSnapshot)
    assert seen[0].identity == body["source_artifacts"]["board_identity"]


@pytest.mark.parametrize("dashboard_safe", [False, True])
def test_card_built_from_a_different_board_cannot_claim_ready(
    hosted: Path, dashboard_safe: bool
) -> None:
    # A caller that supplies readiness without its board snapshot: the card reloads and
    # finds the refreshed board Y, while readiness certified X.
    readiness = evaluate_readiness(hosted, thresholds=_thresholds())
    assert readiness.ready is True and readiness.evidence["board"]["run_id"] == "X"
    _write(hosted, _board("Y", datetime.now(UTC)))

    response = fa._picks_response_uncached(
        _request(), dashboard_safe=dashboard_safe, season=2026, readiness=readiness
    )
    body = json.loads(response.get_body())

    assert body.get("serving_status") != "READY"
    if dashboard_safe:
        assert response.status_code == 200
        assert body["serving_status"] == "DEGRADED_RESEARCH_ONLY"
        assert body["staking_ready"] is False
        assert body["official_bets"] == []
        assert body["warnings"][0].startswith(BOARD_SNAPSHOT_MISMATCH)
    else:
        assert response.status_code == 503
        assert body["ready"] is False
        assert body["blockers"][0].startswith(BOARD_SNAPSHOT_MISMATCH)


def test_fetch_path_fails_closed_on_board_mismatch(
    hosted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fetch route passes one snapshot to both; a card that still reports another
    # board (here forced) must not be served as READY.
    readiness = evaluate_readiness(hosted, thresholds=_thresholds())
    monkeypatch.setattr(fa, "evaluate_readiness", lambda *a, **k: readiness)
    monkeypatch.setattr(fa, "run_prediction_board", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(fa, "persist_data_dir", lambda *a, **k: 0)
    monkeypatch.setattr(fa, "asdict", lambda _result: {})
    other = {"run_id": "Y", "generated_at_utc": None, "board_sha256": None}
    card = SimpleNamespace(payload={"picks": [], "source_artifacts": {"board_identity": other}})
    monkeypatch.setattr(fa, "build_today_pick_card", lambda *a, **k: card)
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-only-key")
    request = func.HttpRequest(method="POST", url="/fetch/nfl", body=b"", params={"season": "2026"})

    body = json.loads(fa._fetch_nfl_response(request).get_body())

    assert body["ready"] is False
    assert body["pick_card"]["ready"] is False
    assert body["pick_card"]["blockers"][-1].startswith(BOARD_SNAPSHOT_MISMATCH)


def test_snapshot_rebuild_loads_the_board_once_for_readiness_and_every_horizon(
    hosted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Ledger:
        def __init__(self, _: Any) -> None:
            pass

        def for_season(self, _: int) -> tuple[Any, ...]:
            return ()

    monkeypatch.setattr("gbsv_nfl.tracking.ledger.BetRecordStore", _Ledger)
    monkeypatch.setattr(
        "gbsv_nfl.pipeline.kickoff_windows.get_current_nfl_season", lambda *a, **k: 2026
    )
    seen = _refresh_after_readiness(monkeypatch, hosted)
    loads: list[BoardSnapshot] = []
    real_load = load_board_snapshot

    def counting_load(data_dir: Path) -> BoardSnapshot:
        loads.append(real_load(data_dir))
        return loads[-1]

    monkeypatch.setattr(fa, "load_board_snapshot", counting_load)
    horizon_boards: list[Any] = []
    real_build = fa._build_picks_snapshot_with_ledger_records

    def build(*args: Any, **kwargs: Any) -> bytes | None:
        horizon_boards.append(kwargs.get("board"))
        body = real_build(*args, **kwargs)
        # Another refresh between horizons: later horizons still serve the snapshot.
        _write(hosted, _board(f"Z{len(horizon_boards)}", datetime.now(UTC)))
        return body

    monkeypatch.setattr(fa, "_build_picks_snapshot_with_ledger_records", build)
    results = fa._rebuild_picks_snapshots_locked(Settings())

    assert len(loads) == 1
    assert seen == [loads[0]]
    assert len(horizon_boards) == len(fa._PICKS_SNAPSHOT_KEYS)
    assert all(board is loads[0] for board in horizon_boards)
    assert all(h["published"] for h in results["horizons"].values())


def test_snapshot_horizon_bodies_all_serve_the_certified_board(
    hosted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = load_board_snapshot(hosted)
    readiness = evaluate_readiness(hosted, thresholds=_thresholds(), board=snapshot)
    bodies = []
    for key in fa._PICKS_SNAPSHOT_KEYS:
        _write(hosted, _board(f"refresh-{key[1] or 'default'}", datetime.now(UTC)))
        body = fa._build_picks_snapshot_with_ledger_records(
            key, Settings(), 2026, (), readiness=readiness, board=snapshot
        )
        assert body is not None
        bodies.append(json.loads(body))
    assert {doc["source_artifacts"]["board_run_id"] for doc in bodies} == {"X"}
    assert {doc["serving_status"] for doc in bodies} == {"READY"}


# ------------------------------------------------------------------- feature summary


def test_board_joint_features_publishes_numeric_inputs_only() -> None:
    now = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
    board = _board(
        "X",
        now,
        joint={
            "model_id": "joint_test_only",
            "qb_names": ["must-not-be-published"],
            "features": {"elo": 2.5, "inj_d": -1.0, "bad": "text", "nan": float("nan")},
        },
    )
    block = board_joint_features(board, "g1")
    assert block["available"] is True
    assert block["model_id"] == "joint_test_only"
    assert block["features"] == {"elo": 2.5, "inj_d": -1.0}
    assert block["feature_count"] == 2 and block["dropped_feature_count"] == 2
    assert "must-not-be-published" not in json.dumps(block)
    assert board_joint_features(board, "other")["available"] is False


@pytest.mark.parametrize(
    "joint",
    [
        None,
        "not-a-dict",
        {"model_id": "j"},
        {"features": "text"},
        {"features": []},
        {"features": {}},
        {"features": {"a": "text", "b": None, "c": True}},
    ],
)
def test_board_joint_features_reports_missing_or_malformed_blocks(joint: Any) -> None:
    board = _board("X", datetime(2026, 9, 9, tzinfo=UTC), joint=joint)
    block = board_joint_features(board, "g1")
    assert block["available"] is False and block["reason"]


def test_board_joint_features_withheld_when_not_market_input_free() -> None:
    board = _board("X", datetime(2026, 9, 9, tzinfo=UTC), joint={"features": {"elo": 1.0}})
    board["games"][0]["prediction"]["market_inputs_used"] = True
    block = board_joint_features(board, "g1")
    assert block["available"] is False and "market-input" in block["reason"]


def _diagnostics_game(payload: dict[str, Any]) -> dict[str, Any]:
    games = payload["model_diagnostics"]["games"]
    assert len(games) == 1
    return cast(dict[str, Any], games[0])


@pytest.mark.stats_source
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_feature_summary_comes_from_the_served_board(mock_schedules: Any, tmp_path: Path) -> None:
    now = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
    mock_schedules.return_value.fetch.return_value.records = (_record(now + timedelta(hours=2)),)
    board = _board(
        "X", now, joint={"model_id": "joint_test_only", "features": {"elo": 1.5, "wind": 0.0}}
    )
    payload = build_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=now,
        lookahead_hours=24,
        observations=(),
        board=BoardSnapshot(board),
    ).payload
    summary = _diagnostics_game(payload)["feature_summary"]
    assert summary["available"] is True
    assert summary["source"] == "board_components_joint_features"
    assert summary["reason"] is None
    joint = summary["board_joint"]
    assert joint["features"] == {"elo": 1.5, "wind": 0.0}
    assert joint["board_run_id"] == "X"
    assert joint["computed_at_utc"] == now.isoformat()
    assert "stack_b_fallback" not in summary  # no retained Stack B row for this game


@pytest.mark.stats_source
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_feature_summary_keeps_stack_b_row_only_as_labelled_provenance(
    mock_schedules: Any, tmp_path: Path
) -> None:
    now = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
    mock_schedules.return_value.fetch.return_value.records = (_record(now + timedelta(hours=2)),)
    pipeline_dir = tmp_path / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True)
    feature_row = {"game_id": "g1", "season": 2026, "rest_diff": 3, "temp": 60.0}
    (pipeline_dir / "features.json").write_text(json.dumps([feature_row]), encoding="utf-8")
    (pipeline_dir / "predictions.json").write_text("[]", encoding="utf-8")
    (pipeline_dir / "pipeline_run.json").write_text(
        json.dumps({"season": 2026, "run_completed_utc": now.isoformat()}), encoding="utf-8"
    )
    board = _board("X", now, joint={"features": {"elo": 1.5}})
    payload = build_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=now,
        lookahead_hours=24,
        observations=(),
        board=BoardSnapshot(board),
    ).payload
    summary = _diagnostics_game(payload)["feature_summary"]
    assert payload["source_artifacts"]["pipeline_artifact_status"] == "LOADED"
    assert summary["source"] == "board_components_joint_features"
    fallback = summary["stack_b_fallback"]
    assert "provenance only" in fallback["provenance"]
    assert fallback["context"]["rest_difference_days"] == 3


@pytest.mark.stats_source
@pytest.mark.parametrize("joint", [None, "bad", {"features": {"x": "y"}}])
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_missing_or_malformed_board_features_never_fail_the_card(
    mock_schedules: Any, joint: Any, tmp_path: Path
) -> None:
    now = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
    mock_schedules.return_value.fetch.return_value.records = (_record(now + timedelta(hours=2)),)
    board = _board("X", now, joint=joint)
    board["games"][0]["prediction"]["components"] = (
        "not-a-dict" if joint == "bad" else board["games"][0]["prediction"].get("components")
    )
    payload = build_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=now,
        lookahead_hours=24,
        observations=(),
        board=BoardSnapshot(board),
    ).payload
    summary = _diagnostics_game(payload)["feature_summary"]
    assert summary["available"] is False
    assert summary["source"] is None
    assert summary["reason"] == summary["board_joint"]["reason"]
    assert payload["source_artifacts"]["board_status"] == "SERVED"


@pytest.mark.stats_source
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_feature_summary_unavailable_when_board_is_blocked(
    mock_schedules: Any, tmp_path: Path
) -> None:
    now = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
    mock_schedules.return_value.fetch.return_value.records = (_record(now + timedelta(hours=2)),)
    stale = _board("X", now - timedelta(days=30), joint={"features": {"elo": 1.5}})
    payload = build_today_pick_card(
        tmp_path,
        season=2026,
        now_utc=now,
        lookahead_hours=24,
        observations=(),
        board=BoardSnapshot(stale),
    ).payload
    summary = _diagnostics_game(payload)["feature_summary"]
    assert summary["available"] is False
    assert summary["board_joint"]["reason"].startswith("board not served:")


@pytest.mark.parametrize("dashboard_safe", [False, True])
def test_live_picks_logged_for_every_served_card_mode(
    hosted: Path, dashboard_safe: bool, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    with caplog.at_level(logging.INFO, logger="function_app"):
        response = fa._picks_response_uncached(
            _request(), dashboard_safe=dashboard_safe, season=2026
        )
    assert response.status_code == 200
    records = [r for r in caplog.records if r.getMessage().startswith("LIVE_PICKS:")]
    assert len(records) == 1
    dims = records[0].custom_dimensions  # type: ignore[attr-defined]
    assert dims["event"] == "live_picks" and isinstance(dims["live_pick_count"], int)
    assert len(json.loads(dims["live_picks"])) == dims["live_pick_count"]


@pytest.mark.parametrize("dashboard_safe", [False, True])
def test_live_picks_not_logged_when_board_identity_fails(
    hosted: Path, dashboard_safe: bool, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    readiness = evaluate_readiness(hosted, thresholds=_thresholds())
    _write(hosted, _board("Y", datetime.now(UTC)))
    with caplog.at_level(logging.INFO, logger="function_app"):
        fa._picks_response_uncached(
            _request(), dashboard_safe=dashboard_safe, season=2026, readiness=readiness
        )
    assert not any(r.getMessage().startswith("LIVE_PICKS:") for r in caplog.records)


def test_fetch_path_logs_live_picks_only_for_a_ready_card(
    hosted: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    readiness = evaluate_readiness(hosted, thresholds=_thresholds())
    monkeypatch.setattr(fa, "evaluate_readiness", lambda *a, **k: readiness)
    monkeypatch.setattr(fa, "run_prediction_board", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(fa, "persist_data_dir", lambda *a, **k: 0)
    monkeypatch.setattr(fa, "asdict", lambda _result: {})
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-only-key")
    same = readiness.evidence["board"]["identity"]
    request = func.HttpRequest(method="POST", url="/fetch/nfl", body=b"", params={"season": "2026"})

    def card_with(identity: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(
            payload={
                "picks": [],
                "official_bets": [],
                "source_artifacts": {"board_identity": identity},
            }
        )

    monkeypatch.setattr(fa, "build_today_pick_card", lambda *a, **k: card_with(same))
    with caplog.at_level(logging.INFO, logger="function_app"):
        fa._fetch_nfl_response(request)
    assert sum(r.getMessage().startswith("LIVE_PICKS:") for r in caplog.records) == 1

    caplog.clear()
    other = {"run_id": "Y", "generated_at_utc": None, "board_sha256": None}
    monkeypatch.setattr(fa, "build_today_pick_card", lambda *a, **k: card_with(other))
    with caplog.at_level(logging.INFO, logger="function_app"):
        fa._fetch_nfl_response(request)
    assert not any(r.getMessage().startswith("LIVE_PICKS:") for r in caplog.records)
