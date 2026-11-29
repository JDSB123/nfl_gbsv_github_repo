"""Refit job wiring: batch kind, ACA target, weekly timer, Bicep, CLI, board/card payloads,
point-in-time replay and the nflverse fetcher (all offline; SYNTHETIC TEST-ONLY inputs)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from synthetic_refit_data import FakeBlobStore
from typer.testing import CliRunner

from gbsv_nfl.batch import aca_runner
from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.models import model_lifecycle as life

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _restore() -> Iterator[None]:
    yield
    reg.restore_baseline()
    reg.RUNTIME.reset()


def _call_timer(timer: Any) -> None:
    fn = getattr(timer, "_function", None)
    target = fn.get_user_function() if fn is not None else timer
    target(None)


def test_refit_kind_runs_on_the_train_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NFL_ACA_SUBSCRIPTION_ID", "3a1a4a94-45a5-4f7c-8ada-97978221052c")
    monkeypatch.setenv("NFL_ACA_RESOURCE_TOKEN", "tok12")
    assert aca_runner.resolve_job_target("refit").job_name == "azcaj-train-tok12"
    assert aca_runner.resolve_job_target("train").job_name == "azcaj-train-tok12"
    with pytest.raises(aca_runner.BatchJobConfigError):
        aca_runner.resolve_job_target("selfcheck")


def test_refit_timer_dispatches_only_with_stack_b_retired(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa

    started: list[str] = []
    monkeypatch.setattr(fa, "_dispatch_batch_job", lambda kind, label: started.append(kind))
    monkeypatch.delenv("GBSV_NFL_STACK_B_ENABLED", raising=False)
    monkeypatch.delenv("NFL_BATCH_RUNNER", raising=False)  # refit never runs in-process
    _call_timer(fa.model_refit_timer)
    assert started == ["refit"]
    monkeypatch.setenv("GBSV_NFL_STACK_B_ENABLED", "true")
    _call_timer(fa.model_refit_timer)
    monkeypatch.delenv("GBSV_NFL_STACK_B_ENABLED")
    monkeypatch.setenv(fa.MODEL_REFIT_ENABLED_ENV, "false")
    _call_timer(fa.model_refit_timer)
    assert started == ["refit"]


def test_refit_timer_schedule_is_tuesday_after_mnf() -> None:
    app = (ROOT / "function_app.py").read_text(encoding="utf-8")
    match = re.search(r'schedule="([^"]+)"[^)]*\)\s*def model_refit_timer', app, re.S)
    assert match is not None
    _sec, _minute, hour, _dom, _mon, dow = match.group(1).split()
    assert (dow, int(hour)) == ("2", 12)  # Tuesday 12:xx UTC


def test_run_model_refit_once_lease_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa
    from gbsv_nfl.models import refit_job

    monkeypatch.setattr(fa, "open_container", lambda: None)
    assert fa.run_model_refit_once(runner="aca") == "skipped"
    store = FakeBlobStore()
    monkeypatch.setattr(fa, "open_container", lambda: store)
    monkeypatch.setattr(fa, "_acquire_model_lock", lambda *a: None)
    assert fa.run_model_refit_once(runner="aca") == "lock_held"

    released: list[bool] = []
    lock = SimpleNamespace(release=lambda: released.append(True))
    monkeypatch.setattr(fa, "_acquire_model_lock", lambda *a: lock)
    monkeypatch.setattr(fa, "record_model_run_duration", lambda *a, **k: False)
    monkeypatch.setattr(
        refit_job, "run_refit", lambda s, **k: {"version": "v", "promotable": False}
    )
    assert fa.run_model_refit_once(runner="aca") == "succeeded"

    def boom(s: Any, **k: Any) -> Any:
        raise RuntimeError("nflverse down")

    monkeypatch.setattr(refit_job, "run_refit", boom)
    with pytest.raises(RuntimeError):
        fa.run_model_refit_once(runner="aca")
    assert released == [True, True]


def test_batch_job_refit_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as fa
    from gbsv_nfl import batch_job

    calls: list[str] = []

    def body(runner: str) -> str:
        calls.append(runner)
        return "ok"

    monkeypatch.setattr(fa, "run_model_refit_once", body)
    monkeypatch.setattr("gbsv_nfl.telemetry.configure_telemetry", lambda: False)
    assert "refit" in batch_job.KINDS
    assert batch_job.main(["refit"]) == 0
    assert calls == ["aca"]


def test_jobs_bicep_runs_refit_on_train_job_unless_stack_b() -> None:
    jobs = (ROOT / "infra/aca/jobs.bicep").read_text(encoding="utf-8")
    assert "var trainRunKind = stackBEnabled == 'true' ? 'train' : 'refit'" in jobs
    assert "runKind: trainRunKind" in jobs and "args: [ spec.runKind ]" in jobs
    assert "kindEnv[spec.runKind]" in jobs
    assert "{ name: 'GBSV_NFL_REFIT_AUTO_PROMOTE', value: 'false' }" in jobs
    assert "kind: 'train', cpu: json('2.0'), memory: '4Gi', timeout: 10800" in jobs


def test_slow_threshold_covers_the_refit_budget() -> None:
    from gbsv_nfl import telemetry

    assert telemetry.MODEL_RUN_SLOW_SECONDS["model_refit"] == 9000.0


def _publish_set(store: FakeBlobStore) -> str:
    body = reg.baseline_set().model_dump(mode="json")
    body.update(version="refit-x", kind="refit_candidate", parent_version="0")
    body["groups"]["joint"]["stack"]["v4"] = 0.75
    cs = reg.CoefficientSet.model_validate(body)
    data = reg.canonical_bytes(cs)
    store.upload_blob(reg.coefficients_blob(cs.version), data)
    pointer = reg.ActivePointer(
        schema_version=reg.POINTER_SCHEMA_VERSION,
        version=cs.version,
        sha256=reg.sha256_hex(data),
        promoted_at_utc=datetime(2026, 12, 1, tzinfo=UTC),
        previous_version="0",
        action="promote",
        actor="test",
    )
    store.upload_blob(reg.ACTIVE_POINTER_BLOB, reg.canonical_bytes(pointer))
    return cs.version


def _board(tmp_path: Path) -> dict[str, Any]:
    from test_prediction_board import _game, _record

    from gbsv_nfl.pipeline.board import public_board_view, run_prediction_board
    from gbsv_nfl.settings import Settings

    settings = Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None, store_backend="sqlite")
    with (
        patch("gbsv_nfl.pipeline.board.NflverseSchedules") as schedules,
        patch("gbsv_nfl.pipeline.board._stats_ensemble_predictions", lambda *a, **k: {}),
        patch("gbsv_nfl.pipeline.board._forecast_picks", lambda *a, **k: {}),
    ):
        schedules.return_value.fetch.return_value = SimpleNamespace(records=(_record(_game()),))
        result = run_prediction_board(
            settings, 2026, capture_limit=0, now_utc=datetime(2026, 8, 31, 16, tzinfo=UTC)
        )
    board: dict[str, Any] = json.loads((Path(result.output_dir) / "board.json").read_text())
    view = public_board_view(board)
    assert view["coefficient_version"] == board["coefficient_version"]
    assert view["coefficients"] == board["coefficients"]
    return board


def test_board_publishes_baseline_coefficient_source(tmp_path: Path) -> None:
    board = _board(tmp_path)
    assert board["coefficient_version"] == "0"
    assert board["coefficient_source"] == reg.SOURCE_BASELINE
    assert board["coefficients"]["coefficient_groups_sha256"] == reg.groups_sha256(
        reg.baseline_set()
    )


def test_board_publishes_and_serves_the_active_registry_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gbsv_nfl.models import stats_joint_coefs
    from gbsv_nfl.storage import blob_sync

    store = FakeBlobStore()
    version = _publish_set(store)
    monkeypatch.setattr(blob_sync, "open_container", lambda: store)
    reg.RUNTIME.reset()
    board = _board(tmp_path)
    assert (board["coefficient_version"], board["coefficient_source"]) == (version, "registry")
    assert stats_joint_coefs.STACK["v4"] == 0.75


def test_readiness_evidence_names_the_board_coefficients(tmp_path: Path) -> None:
    from gbsv_nfl.evaluation.readiness_strict import evaluate_readiness

    _board(tmp_path)
    report = evaluate_readiness(tmp_path)
    assert report.evidence["board"]["coefficient_version"] == "0"
    assert report.evidence["board"]["coefficient_source"] == reg.SOURCE_BASELINE


def test_cli_registry_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl import cli_models
    from gbsv_nfl.cli import app

    runner = CliRunner()
    out = tmp_path / "baseline.json"
    res = runner.invoke(app, ["models", "export-baseline", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert out.read_bytes() == reg.BASELINE_JSON.read_bytes()

    res = runner.invoke(app, ["models", "registry-status"])
    assert res.exit_code == 2  # no blob storage configured: explicit, never a fake status

    store = FakeBlobStore()
    monkeypatch.setattr(cli_models, "_registry_store", lambda: store)
    res = runner.invoke(app, ["models", "registry-status"])
    assert res.exit_code == 0 and json.loads(res.output)["active_version"] == "0"
    res = runner.invoke(app, ["models", "promote", "nope", "--actor", "owner"])
    assert res.exit_code == 1 and "REFUSED" in res.output
    res = runner.invoke(app, ["models", "rollback", "--actor", "owner"])
    assert res.exit_code == 1 and "REFUSED" in res.output

    body = reg.baseline_set().model_dump(mode="json")
    body.update(version="refit-cli", kind="refit_candidate", parent_version="0")
    body["groups"]["joint"]["stack"]["v4"] = 0.7
    cs = reg.CoefficientSet.model_validate(body)
    data = reg.canonical_bytes(cs)
    store.upload_blob(reg.coefficients_blob(cs.version), data)
    evaluation = {
        "candidate_version": cs.version,
        "candidate_sha256": reg.sha256_hex(data),
        "active_version": "0",
        "gate": {"rule_id": life.RULE_ID, "promotable": True, "reasons": []},
    }
    store.upload_blob(reg.evaluation_blob(cs.version), json.dumps(evaluation).encode())
    res = runner.invoke(app, ["models", "promote", "refit-cli", "--actor", "owner"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["version"] == "refit-cli"
    res = runner.invoke(app, ["models", "rollback", "--actor", "owner", "--reason", "test"])
    assert res.exit_code == 0 and json.loads(res.output)["version"] == "0"


# --- point-in-time replay --------------------------------------------------------------------


def _replay_cache(tmp: Path, season: int) -> None:
    from gbsv_nfl.models import pit_replay

    for path in pit_replay.required_inputs(season, tmp):
        path.write_bytes(b"")
    rows = []
    for s in (season - 1, season):
        for week in (1, 2, 3):
            done = s < season or week < 3
            rows.append(
                {
                    "game_id": f"{s}_{week:02d}_AAA_BBB",
                    "season": s,
                    "week": week,
                    "game_type": "REG",
                    "home_team": "BBB",
                    "away_team": "SD",
                    "home_score": 21 if done else None,
                    "away_score": 17 if done else None,
                    "result": 4 if done else None,
                    "home_rest": 7,
                    "away_rest": 7,
                    "location": "Home",
                    "roof": "outdoors",
                    "temp": 60,
                    "wind": 9,
                    "home_qb_name": "Home Qb",
                    "away_qb_name": "Away Qb",
                    "home_qb_id": "h-id",
                    "away_qb_id": "a-id",
                    "div_game": 0,
                    "gameday": f"{s}-09-{10 + week}",
                    "stadium_id": "X",
                }
            )
    pd.DataFrame(rows).to_csv(tmp / "games.csv", index=False)


def test_pit_replay_is_point_in_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl.models import pit_replay, stats_ensemble

    _replay_cache(tmp_path, 2025)
    for name in (
        "parse_snap_counts_csv",
        "parse_qbr_csv",
        "parse_ngs_csv",
        "parse_depth_csv",
    ):
        monkeypatch.setattr(pit_replay, name, lambda *a, **k: [])
    monkeypatch.setattr(pit_replay, "aggregate_pbp_all", lambda payload: ([], [], []))
    monkeypatch.setattr(pit_replay, "normalize_injuries_csv", lambda *a, **k: [])
    monkeypatch.setattr(pit_replay, "nflverse_qb_out", lambda *a, **k: {})
    monkeypatch.setattr(pit_replay, "team_availability", lambda *a, **k: (0.0, 1.0))
    seen: list[tuple[list[Any], list[Any]]] = []

    def fake_predict(targets: Any, history: Any, **kw: Any) -> list[dict[str, Any]]:
        seen.append((list(targets), list(history)))
        return [
            {
                "game_id": t.game_id,
                "model_id": "stats_ensemble_v5_joint",
                "ensemble": {"home_margin": 1.0, "total": 44.0},
                "components": {
                    "elo": {"home_margin": 1.0},
                    "massey": {"home_margin": 1.0},
                    "offdef_ridge": {"home_margin": 1.0},
                    "poisson_glm": {"home_margin": 1.0},
                    "poisson": {"total": 44.0},
                    "joint": {"qb_adjust": {"margin": 1.0}, "features": {"elo": 0.5}},
                },
            }
            for t in targets
        ]

    monkeypatch.setattr(stats_ensemble, "predict", fake_predict)
    frame = pit_replay.replay_season(2025, mode="pregame", cache=tmp_path)
    assert list(frame["week"]) == [1, 2]  # only completed weeks are replayed
    assert {"qbadj_margin", "f_elo"} <= set(frame.columns)
    for targets, history in seen:
        week = targets[0].week
        assert all((h.season, h.week) < (2025, week) for h in history)
        assert all(t.home_score is None and t.away_score is None for t in targets)
        assert all(t.temp is None and t.wind is None for t in targets)  # pregame: no weather
        assert all(t.home_qb is None and t.home_qb_id is None for t in targets)  # blind QB
        assert all(t.away == "LAC" for t in targets)  # team aliases
    seen.clear()
    assert len(pit_replay.replay_season(2025, mode="sched", cache=tmp_path, max_week=1)) == 1
    assert seen[0][0][0].home_qb == "Home Qb" and seen[0][0][0].temp == 60
    with pytest.raises(ValueError, match="mode"):
        pit_replay.replay_season(2025, mode="nope", cache=tmp_path)
    (tmp_path / "games.csv").unlink()
    with pytest.raises(FileNotFoundError):
        pit_replay.replay_season(2025, mode="pregame", cache=tmp_path)
    out = tmp_path / "out" / "bt.csv"
    pit_replay.write_atomic_csv(frame, out)
    assert len(pd.read_csv(out)) == 2


def test_nflverse_cache_manifest_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    from gbsv_nfl.providers import nflverse_cache

    fetched: list[str] = []

    def fake_fetch(url: str, dest: Path) -> None:
        fetched.append(dest.name)
        dest.write_bytes(url.encode())

    manifest = nflverse_cache.build_cache(tmp_path, 2025, 2025, fetcher=fake_fetch, log=print)
    assert set(manifest) == set(nflverse_cache.targets(2025, 2025))
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    fetched.clear()
    nflverse_cache.build_cache(
        tmp_path, 2025, 2025, fetcher=fake_fetch, refresh=lambda n: n == "games.csv"
    )
    assert fetched == ["games.csv"]
    assert set(nflverse_cache.targets(2024, 2025, pbp_only=True)) == {
        "pbp_2024.csv.gz",
        "pbp_2025.csv.gz",
    }

    calls: list[int] = []

    class Resp:
        def __init__(self) -> None:
            self.chunks = [b"data", b""]

        def __enter__(self) -> Resp:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def read(self, n: int) -> bytes:
            return self.chunks.pop(0)

    def flaky(req: Any, timeout: int) -> Resp:
        calls.append(1)
        if len(calls) < 2:
            raise OSError("reset")
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    dest = tmp_path / "x.csv"
    nflverse_cache.fetch("https://example.invalid/x", dest, sleep=lambda s: None)
    assert dest.read_bytes() == b"data" and len(calls) == 2
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout: (_ for _ in ()).throw(OSError("down")),
    )
    with pytest.raises(OSError):
        nflverse_cache.fetch("https://example.invalid/y", tmp_path / "y", 2, lambda s: None)
    assert not (tmp_path / "y").exists()
