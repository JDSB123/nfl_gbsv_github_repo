"""Test-only release failure cases; no provider or cloud calls are made."""

from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from gbsv_nfl.deployment_validation import validate_deployment_payloads
from gbsv_nfl.domain.markets import EXPECTED_CELLS
from gbsv_nfl.pipeline.board import public_board_view, run_prediction_board
from gbsv_nfl.release_metadata import (
    MANIFEST_NAME,
    build_release_manifest,
    load_release_metadata,
)
from gbsv_nfl.settings import Settings
from scripts.ado.package_release import build_package, verify_package

_NOW = datetime(2026, 10, 19, 12, tzinfo=UTC)
_REVISION = "a" * 40


@pytest.fixture
def source_tree(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    (root / "src/gbsv_nfl").mkdir(parents=True)
    for name in (
        "function_app.py",
        "host.json",
        "pyproject.toml",
        "README.md",
        "requirements.txt",
        "uv.lock",
    ):
        (root / name).write_text(f"TEST_ONLY {name}\n", encoding="utf-8")
    (root / "src/gbsv_nfl/__init__.py").write_text("# TEST_ONLY package\n", encoding="utf-8")
    (root / "src/gbsv_nfl/fixture.json").write_text('{"test_only": true}\n', encoding="utf-8")
    for directory in ("data", "docs", "src/gbsv_nfl/__pycache__"):
        (root / directory).mkdir(parents=True)
        (root / directory / "mutable.txt").write_text("TEST_ONLY excluded\n", encoding="utf-8")
    return root


def test_release_manifest_binds_runtime_files_and_excludes_mutable_paths(source_tree: Path) -> None:
    manifest = build_release_manifest(source_tree, _REVISION)
    (source_tree / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    assert load_release_metadata(source_tree)["status"] == "VERIFIED"
    assert "src/gbsv_nfl/fixture.json" in manifest["files"]
    assert not any("__pycache__" in name for name in manifest["files"])
    assert not any(name.startswith(("data/", "docs/")) for name in manifest["files"])
    (source_tree / "data/mutable.txt").write_text("changed", encoding="utf-8")
    assert load_release_metadata(source_tree)["status"] == "VERIFIED"
    (source_tree / "function_app.py").write_text("changed", encoding="utf-8")
    assert load_release_metadata(source_tree)["status"] == "INVALID"


def test_release_manifest_missing_or_malformed_never_claims_a_revision(source_tree: Path) -> None:
    assert load_release_metadata(source_tree)["status"] == "UNAVAILABLE"
    (source_tree / MANIFEST_NAME).write_text("not JSON", encoding="utf-8")
    metadata = load_release_metadata(source_tree)
    assert metadata["status"] == "INVALID"
    assert "source_revision" not in metadata


def test_release_package_verifies_revision_and_bundles_runtime_assets(
    source_tree: Path, tmp_path: Path
) -> None:
    package = tmp_path / "package.zip"
    metadata = build_package(source_tree, package, _REVISION)
    assert metadata["source_revision"] == _REVISION
    assert verify_package(package, _REVISION) == metadata
    assert package.with_suffix(".manifest.json").is_file()
    with ZipFile(package) as archive:
        assert "src/gbsv_nfl/fixture.json" in archive.namelist()
        assert MANIFEST_NAME in archive.namelist()
        assert "data/mutable.txt" not in archive.namelist()
    with pytest.raises(ValueError, match="expected source revision"):
        verify_package(package, "b" * 40)


def test_release_package_rejects_modified_runtime_file(source_tree: Path, tmp_path: Path) -> None:
    package = tmp_path / "package.zip"
    build_package(source_tree, package, _REVISION)
    tampered = tmp_path / "tampered.zip"
    with ZipFile(package) as original, ZipFile(tampered, "w") as changed:
        for info in original.infolist():
            changed.writestr(
                info,
                b"tampered" if info.filename == "requirements.txt" else original.read(info),
            )
    with pytest.raises(ValueError, match="do not match"):
        verify_package(tampered, _REVISION)


def test_release_package_is_readable_by_worker_after_owner_changes(
    source_tree: Path, tmp_path: Path
) -> None:
    # Build inputs can have a restrictive umask; extraction need not preserve
    # the CI owner's identity. Every runtime file, including the generated
    # manifest, must grant read access to the eventual unprivileged worker.
    (source_tree / "function_app.py").chmod(0o600)
    package = tmp_path / "worker-readable.zip"
    build_package(source_tree, package, _REVISION)
    with ZipFile(package) as archive:
        assert MANIFEST_NAME in archive.namelist()
        for info in archive.infolist():
            assert info.create_system == 3, info.filename
            assert info.external_attr >> 16 == stat.S_IFREG | 0o644, info.filename
    assert verify_package(package, _REVISION)["status"] == "VERIFIED"


@pytest.mark.parametrize("restricted_name", [MANIFEST_NAME, "function_app.py"])
def test_release_package_rejects_owner_only_member_with_valid_content_hashes(
    source_tree: Path, tmp_path: Path, restricted_name: str
) -> None:
    package = tmp_path / "package.zip"
    build_package(source_tree, package, _REVISION)
    restricted = tmp_path / "owner-only.zip"
    with ZipFile(package) as original, ZipFile(restricted, "w") as changed:
        for info in original.infolist():
            if info.filename == restricted_name:
                info.external_attr = (stat.S_IFREG | 0o600) << 16
            changed.writestr(info, original.read(info))
    with pytest.raises(ValueError, match="Unix mode 0644"):
        verify_package(restricted, _REVISION)


def _payloads() -> tuple[dict[str, Any], ...]:
    release = {
        "status": "VERIFIED",
        "source_revision": _REVISION,
        "requirements_sha256": "b" * 64,
        "uv_lock_sha256": "c" * 64,
        "source_tree_sha256": "d" * 64,
    }
    health = {
        "status": "alive",
        "serving_readiness": "not_evaluated",
        "expected_cells_per_game": 15,
        "production_fetch": "/fetch/nfl",
        "release": copy.deepcopy(release),
    }
    cells: list[dict[str, Any]] = [
        {"segment": cell.segment.value, "market": cell.market.value, "availability": "UNAVAILABLE"}
        for cell in EXPECTED_CELLS
    ]
    cells[0].update(
        availability="AVAILABLE",
        bookmaker="TEST_ONLY_BOOK",
        american_price=-110,
        quote_timestamp_utc=(_NOW - timedelta(minutes=5)).isoformat(),
    )
    scope = {"count": 15, "cells": copy.deepcopy(cells)}
    board = {
        "release": copy.deepcopy(release),
        "status": "AVAILABLE",
        "freshness": "FRESH",
        "generated_at_utc": (_NOW - timedelta(minutes=10)).isoformat(),
        "staking_policy": "PASS",
        "production_fetch": "/fetch/nfl",
        "expected_cells_per_game": 15,
        "model_version": "TEST_ONLY_MODEL",
        "run_id": "TEST_ONLY_RUN",
        "quoted_games": [
            {
                "game_id": "TEST_ONLY_GAME",
                "kickoff_utc": (_NOW + timedelta(hours=1)).isoformat(),
                "cells": cells,
                "prediction": {
                    "model_id": "TEST_ONLY_STATS",
                    "ensemble": {
                        "home_points": 24.0,
                        "away_points": 21.0,
                        "home_margin": 3.0,
                        "total": 45.0,
                        "home_win_prob": 0.6,
                    },
                },
            }
        ],
    }
    return health, scope, board, copy.deepcopy(board), release


def _verify(payloads: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    health, scope, predictions, nfl_api, release = payloads
    return validate_deployment_payloads(
        health,
        scope,
        predictions,
        nfl_api,
        expected_revision=_REVISION,
        expected_release=release,
        now_utc=_NOW,
    )


def test_deployment_accepts_fresh_research_with_pass_and_explicit_unsupported_cells() -> None:
    payloads = _payloads()
    payloads[2]["readiness"] = {"ready": False, "blockers": ["TEST_ONLY promotion blocker"]}
    result = _verify(payloads)
    assert result["staking_policy"] == "PASS"
    assert result["predictions"]["fresh_quoted_cells"] == 1
    assert result["predictions"]["usable_future_games"] == 1


@pytest.mark.parametrize("board_index", [2, 3])
@pytest.mark.parametrize(
    "failure",
    [
        "unavailable",
        "empty",
        "stale_board",
        "future_board",
        "stale_quote",
        "no_quote_time",
        "started",
        "no_prediction",
        "nonfinite",
        "wrong_cells",
        "unquoted",
    ],
)
def test_deployment_rejects_unusable_or_stale_data(board_index: int, failure: str) -> None:
    payloads = _payloads()
    board = payloads[board_index]
    game = board["quoted_games"][0]
    if failure == "unavailable":
        board["status"] = "UNAVAILABLE"
    elif failure == "empty":
        board["quoted_games"] = []
    elif failure == "stale_board":
        board["generated_at_utc"] = (_NOW - timedelta(hours=9)).isoformat()
    elif failure == "future_board":
        board["generated_at_utc"] = (_NOW + timedelta(hours=1)).isoformat()
    elif failure == "stale_quote":
        game["cells"][0]["quote_timestamp_utc"] = (_NOW - timedelta(hours=9)).isoformat()
    elif failure == "no_quote_time":
        del game["cells"][0]["quote_timestamp_utc"]
    elif failure == "started":
        game["kickoff_utc"] = (_NOW - timedelta(minutes=1)).isoformat()
    elif failure == "no_prediction":
        game["prediction"] = None
    elif failure == "nonfinite":
        game["prediction"]["ensemble"]["total"] = float("nan")
    elif failure == "wrong_cells":
        game["cells"][0]["market"] = "TEST_ONLY_UNSUPPORTED"
    elif failure == "unquoted":
        game["cells"][0]["availability"] = "UNAVAILABLE"
    with pytest.raises(ValueError):
        _verify(payloads)


@pytest.mark.parametrize(
    "field",
    ["source_revision", "requirements_sha256", "uv_lock_sha256", "source_tree_sha256", "status"],
)
def test_deployment_rejects_a_different_or_unverified_release(field: str) -> None:
    payloads = _payloads()
    payloads[0]["release"][field] = "TEST_ONLY_MISMATCH"
    with pytest.raises(ValueError):
        _verify(payloads)


def test_deployment_rejects_arbitrary_fifteen_pairs() -> None:
    payloads = _payloads()
    payloads[1]["cells"][0]["market"] = "TEST_ONLY_OTHER_MARKET"
    with pytest.raises(ValueError, match="exact 15"):
        _verify(payloads)


@pytest.mark.parametrize("board_index", [2, 3])
@pytest.mark.parametrize("failure", ["missing", "old_revision", "wrong_tree"])
def test_deployment_rejects_a_fresh_board_from_a_previous_release(
    board_index: int, failure: str
) -> None:
    payloads = _payloads()
    board = payloads[board_index]
    if failure == "missing":
        del board["release"]
    elif failure == "old_revision":
        board["release"]["source_revision"] = "e" * 40
    else:
        board["release"]["source_tree_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        _verify(payloads)


def test_board_artifact_records_the_release_that_computed_it(tmp_path: Path) -> None:
    release = _payloads()[4]
    settings = Settings(gbsv_nfl_data_dir=tmp_path, the_odds_api_key=None, store_backend="sqlite")
    with (
        patch("gbsv_nfl.pipeline.board.NflverseSchedules") as schedules,
        patch("gbsv_nfl.pipeline.board.create_observation_store") as store,
        patch("gbsv_nfl.pipeline.board._stats_ensemble_predictions", return_value={}),
        patch("gbsv_nfl.pipeline.board._forecast_picks", return_value={}),
        patch("gbsv_nfl.pipeline.board.load_release_metadata", return_value=release),
        patch("gbsv_nfl.pipeline.board.capture_next_odds_snapshots") as capture,
        patch("gbsv_nfl.props.rec_yds_over.publish_and_grade", return_value={}),
        patch("gbsv_nfl.props.solo_tackles_under.publish_and_grade", return_value={}),
        patch("gbsv_nfl.props.tackles_assists_under.publish_and_grade", return_value={}),
        patch("gbsv_nfl.tracking.publisher.publish_board_to_ledger", return_value=(0, 0)),
    ):
        schedules.return_value.fetch.return_value = SimpleNamespace(records=())
        store.return_value.iter_between_utc.return_value = iter(())
        run_prediction_board(settings, 2026, capture_limit=0, now_utc=_NOW)
    capture.assert_not_called()
    board = json.loads((tmp_path / "predictions/latest.json").read_text())
    assert board["release"] == release
    assert board["capture"] is None
    assert public_board_view(board)["release"] == release


def test_zero_capture_public_board_preserves_stored_quote_provenance() -> None:
    board = _payloads()[2]
    game = board["quoted_games"][0]
    payload = {
        **board,
        "capture": None,
        "games": [
            {
                "game": {"game_id": game["game_id"], "kickoff_utc": game["kickoff_utc"]},
                "prediction": game["prediction"],
                "quoted_cell_count": 1,
                "cells": game["cells"],
            }
        ],
    }
    view = public_board_view(payload, now_utc=_NOW, max_board_age_hours=8)
    visible = view["quoted_games"][0]
    assert visible["captured_this_run"] is False
    assert len(visible["cells"]) == 15
    assert visible["cells"][0]["quote_timestamp_utc"] == game["cells"][0]["quote_timestamp_utc"]
    assert view["release"] == payload["release"]


def test_vulnerability_audit_failure_propagates_to_the_pipeline(tmp_path: Path) -> None:
    # Test-only audit stub: model a known vulnerability/nonzero audit result.
    executable = tmp_path / "pip-audit"
    executable.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    executable.chmod(0o755)
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["bash", str(repo_root / "scripts/ado/audit_runtime.sh"), str(tmp_path / "audit.json")],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1


@pytest.mark.parametrize(
    "failure",
    [None, "unavailable", "health_http", "scope_http", "predictions_http", "api_nfl_http"],
)
def test_postdeploy_shell_enforces_the_validator_without_paid_capture(
    tmp_path: Path, failure: str | None
) -> None:
    """Exercise the actual shell gate with isolated test-only az/curl executables."""
    health, scope, predictions, nfl_api, release = _payloads()
    now = datetime.now(UTC)
    for board in (predictions, nfl_api):
        board["generated_at_utc"] = (now - timedelta(minutes=1)).isoformat()
        game = board["quoted_games"][0]
        game["kickoff_utc"] = (now + timedelta(hours=1)).isoformat()
        game["cells"][0]["quote_timestamp_utc"] = (now - timedelta(minutes=1)).isoformat()
    if failure == "unavailable":
        predictions["status"] = "UNAVAILABLE"
        predictions["quoted_games"] = []
    for name, payload in (
        ("health", health),
        ("scope", scope),
        ("predictions", predictions),
        ("api_nfl", nfl_api),
        ("manifest", release),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    az = tmp_path / "az"
    az.write_text(
        '#!/usr/bin/env bash\ncase "$*" in\n'
        ' *"functionapp show"*) echo test-only.invalid ;;\n'
        ' *"functionapp keys list"*) echo TEST_ONLY_FUNCTION_KEY ;;\n'
        " *) exit 2 ;;\nesac\n",
        encoding="utf-8",
    )
    az.chmod(0o755)
    curl = tmp_path / "curl"
    curl.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\nfrom pathlib import Path\n"
        "root = Path(os.environ['TEST_ONLY_RESPONSES'])\n"
        "url = sys.argv[-1]\n"
        "route = url.rsplit('/', 1)[-1]\n"
        "name = {'health':'health', 'scope':'scope', "
        "'predictions':'predictions', 'nfl':'api_nfl'}[route]\n"
        # Ensure a rejected gate reaches the one-second test deadline without retry sleep.
        "if name == 'health': time.sleep(1)\n"
        "output = Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "output.write_bytes((root / (name + '.json')).read_bytes())\n"
        "with (root / 'requests.txt').open('a') as handle: handle.write(url + '\\n')\n"
        "print('503' if os.environ['TEST_ONLY_HTTP_FAILURE'] == name else '200', end='')\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["bash", str(repo_root / "scripts/ado/verify_postdeploy.sh")],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "AZURE_RESOURCE_GROUP": "TEST_ONLY_NFL_GROUP",
            "AZURE_FUNCTION_NAME": "test-only-function",
            "AZURE_FUNCTION_ROUTE_PREFIX": "",
            "EXPECTED_SOURCE_REVISION": _REVISION,
            "EXPECTED_RELEASE_MANIFEST": str(tmp_path / "manifest.json"),
            "TEST_ONLY_RESPONSES": str(tmp_path),
            "TEST_ONLY_HTTP_FAILURE": failure.removesuffix("_http") if failure else "",
            "VERIFY_MAX_WAIT_SECONDS": "1",
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == (0 if failure is None else 1), result.stderr
    requested = (tmp_path / "requests.txt").read_text().splitlines()
    expected_count = {"health_http": 1, "scope_http": 2, "predictions_http": 3}.get(
        failure or "", 4
    )
    assert len(requested) == expected_count
    assert all("/fetch/" not in url and "/trigger" not in url for url in requested)


@pytest.mark.parametrize("failure", [None, "previous_worker", "unpublished", "busy"])
def test_release_refresh_only_rebuilds_from_stored_quotes_for_the_expected_worker(
    tmp_path: Path, failure: str | None
) -> None:
    health, _, _, _, release = _payloads()
    if failure == "previous_worker":
        health["release"]["source_revision"] = "e" * 40
    refresh = {
        "status": "executed",
        "mode": "board_only",
        "publication": "failed" if failure == "unpublished" else "published",
        "staking_policy": "PASS",
        "persisted_blob_count": 1,
        "run_id": "TEST_ONLY_RUN",
        "board_sha256": "f" * 64,
    }
    for name, payload in (("health", health), ("refresh", refresh), ("manifest", release)):
        (tmp_path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    az = tmp_path / "az"
    az.write_text(
        '#!/usr/bin/env bash\ncase "$*" in\n'
        ' *"functionapp show"*) echo test-only.invalid ;;\n'
        ' *"functionapp keys list"*) echo TEST_ONLY_FUNCTION_KEY ;;\n'
        " *) exit 2 ;;\nesac\n",
        encoding="utf-8",
    )
    az.chmod(0o755)
    curl = tmp_path / "curl"
    curl.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\nfrom pathlib import Path\n"
        "root = Path(os.environ['TEST_ONLY_RESPONSES'])\n"
        "url = sys.argv[-1]\n"
        "method = sys.argv[sys.argv.index('-X') + 1] if '-X' in sys.argv else 'GET'\n"
        "name = 'health' if method == 'GET' else 'refresh'\n"
        "if name == 'health': time.sleep(1)\n"
        "output = Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "output.write_bytes((root / (name + '.json')).read_bytes())\n"
        "with (root / 'requests.jsonl').open('a') as handle:\n"
        "    handle.write(json.dumps({'method': method, 'url': url}) + '\\n')\n"
        "print('409' if name == 'refresh' and os.environ['TEST_ONLY_FAILURE'] == 'busy' "
        "else '200', end='')\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["bash", str(repo_root / "scripts/ado/refresh_release_board.sh")],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "AZURE_RESOURCE_GROUP": "TEST_ONLY_NFL_GROUP",
            "AZURE_FUNCTION_NAME": "test-only-function",
            "AZURE_FUNCTION_ROUTE_PREFIX": "",
            "EXPECTED_SOURCE_REVISION": _REVISION,
            "EXPECTED_RELEASE_MANIFEST": str(tmp_path / "manifest.json"),
            "DEPLOYMENT_SEASON": "",
            "TEST_ONLY_RESPONSES": str(tmp_path),
            "TEST_ONLY_FAILURE": failure or "",
            "REFRESH_MAX_WAIT_SECONDS": "1",
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == (0 if failure is None else 1), result.stderr
    requests = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert requests[0] == {"method": "GET", "url": "https://test-only.invalid/api/health"}
    if failure == "previous_worker":
        assert len(requests) == 1
    else:
        assert requests[1:] == [
            {
                "method": "POST",
                "url": (
                    "https://test-only.invalid/api/pipeline/trigger?board_only=true&force=true"
                ),
            }
        ]
