"""TEST-ONLY shell regression tests. No Azure, sportsbook, or network calls.

The real refresh shell script runs against an isolated clock and HTTP fixtures.
The unchanged endpoint-context and health-validator dependencies are stubbed;
these tests cover retry orchestration/publication gating, not the full application.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
REVISION = "a" * 40


def _run_refresh(
    tmp_path: Path,
    *,
    busy_until: int = 0,
    max_wait: str | None = None,
    health_mismatch_until: int = 0,
    refresh_status: int = 200,
    bad_field: str = "",
    transport_error: bool = False,
    board_published: str = "",
    season: str = "",
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    """Execute the actual shell with all external effects replaced by test doubles."""
    scripts = tmp_path / "scripts" / "ado"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/ado/refresh_release_board.sh", scripts)
    (scripts / "function_endpoint_context.sh").write_text(
        "load_function_endpoint_context() {\n"
        "  default_host_name=test-only.invalid\n"
        "  route_base=\n"
        "  function_key=TEST_ONLY_FUNCTION_KEY\n"
        "}\n",
        encoding="utf-8",
    )
    # This stub intentionally isolates the existing, unchanged health validator.
    (scripts / "verify_payloads.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "args = sys.argv\n"
        "root = Path(args[args.index('--responses') + 1])\n"
        "health = json.loads((root / 'health.json').read_text())\n"
        "expected = args[args.index('--expected-revision') + 1]\n"
        "raise SystemExit(0 if health['release']['source_revision'] == expected else 1)\n",
        encoding="utf-8",
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"source_revision": REVISION}), encoding="utf-8"
    )
    # Bash functions run in the parent shell; this advances SECONDS without sleeping.
    # HTTP fixtures observe that same clock through the curl wrapper's environment.
    (tmp_path / "bash_env").write_text(
        "SECONDS=0\n"
        "sleep() { SECONDS=$((SECONDS + 300)); }\n"
        'curl() { TEST_ONLY_ELAPSED="$SECONDS" "$TEST_ONLY_CURL" "$@"; }\n'
        'python() { "$TEST_ONLY_PYTHON" -S "$@"; }\n',
        encoding="utf-8",
    )
    curl = tmp_path / "curl_fixture"
    curl.write_text(
        f"#!{sys.executable} -S\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "root = Path(os.environ['TEST_ONLY_ROOT'])\n"
        "elapsed = int(os.environ['TEST_ONLY_ELAPSED'])\n"
        "url = args[-1]\n"
        "method = args[args.index('-X')+1] if '-X' in args else 'GET'\n"
        "with (root / 'requests.jsonl').open('a') as handle:\n"
        "    handle.write(json.dumps({'method': method, 'url': url, 'elapsed': elapsed})+'\\n')\n"
        "if method == 'GET' and url == 'https://test-only.invalid/api/nfl':\n"
        "    from datetime import UTC, datetime, timedelta\n"
        "    mode = os.environ['TEST_ONLY_BOARD_PUBLISHED']\n"
        "    fresh = mode in ('new', 'wrong_revision')\n"
        "    when = datetime.now(UTC) + timedelta(seconds=5 if fresh else -86400)\n"
        "    rev = 'b'*40 if mode in ('wrong_revision', 'old') else 'a'*40\n"
        "    payload = {'generated_at_utc': when.isoformat(), 'staking_policy': 'PASS',\n"
        "               'run_id': 'TEST_ONLY_POLLED_RUN', 'board_sha256': 'e'*64,\n"
        "               'release': {'source_revision': rev}}\n"
        "    status = 200\n"
        "elif method == 'GET':\n"
        "    assert url == 'https://test-only.invalid/api/health'\n"
        "    revision = 'b'*40 if elapsed < int(os.environ['TEST_ONLY_HEALTH_UNTIL']) else 'a'*40\n"
        "    payload = {'release': {'source_revision': revision}}\n"
        "    status = 200\n"
        "else:\n"
        "    assert method == 'POST'\n"
        "    assert url.startswith('https://test-only.invalid/api/pipeline/trigger'\n"
        "                          '?board_only=true&force=true')\n"
        "    if os.environ['TEST_ONLY_TRANSPORT_ERROR'] == '1':\n"
        "        raise SystemExit(28)\n"
        "    busy = elapsed < int(os.environ['TEST_ONLY_BUSY_UNTIL'])\n"
        "    status = 409 if busy else int(os.environ['TEST_ONLY_STATUS'])\n"
        "    payload = {'status': 'executed', 'mode': 'board_only', 'publication': 'published',\n"
        "               'staking_policy': 'PASS', 'persisted_blob_count': 1,\n"
        "               'run_id': 'TEST_ONLY_RUN', 'board_sha256': 'f'*64}\n"
        "    bad = os.environ['TEST_ONLY_BAD_FIELD']\n"
        "    if bad == 'zero_count': payload['persisted_blob_count'] = 0\n"
        "    elif bad == 'staking_policy': payload['staking_policy'] = 'BET'\n"
        "    elif bad and bad != 'malformed': payload.pop(bad)\n"
        "output = Path(args[args.index('-o')+1])\n"
        "malformed = method == 'POST' and os.environ['TEST_ONLY_BAD_FIELD'] == 'malformed'\n"
        "output.write_text('invalid JSON' if malformed else json.dumps(payload))\n"
        "print(status, end='')\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    env = {
        **os.environ,
        "BASH_ENV": str(tmp_path / "bash_env"),
        "EXPECTED_SOURCE_REVISION": REVISION,
        "EXPECTED_RELEASE_MANIFEST": str(tmp_path / "manifest.json"),
        "DEPLOYMENT_SEASON": season,
        "TEST_ONLY_ROOT": str(tmp_path),
        "TEST_ONLY_PYTHON": sys.executable,
        "TEST_ONLY_CURL": str(curl),
        "TEST_ONLY_BUSY_UNTIL": str(busy_until),
        "TEST_ONLY_HEALTH_UNTIL": str(health_mismatch_until),
        "TEST_ONLY_STATUS": str(refresh_status),
        "TEST_ONLY_BAD_FIELD": bad_field,
        "TEST_ONLY_TRANSPORT_ERROR": "1" if transport_error else "0",
        "TEST_ONLY_BOARD_PUBLISHED": board_published or "old",
    }
    # Do not inherit an operator's live timeout into an isolated regression test.
    env.pop("REFRESH_MAX_WAIT_SECONDS", None)
    if max_wait is not None:
        env["REFRESH_MAX_WAIT_SECONDS"] = max_wait
    result = subprocess.run(
        ["bash", str(scripts / "refresh_release_board.sh")],
        env=env,
        check=False,
        text=True,
        capture_output=True,
        timeout=20,
    )
    request_file = tmp_path / "requests.jsonl"
    requests = (
        [json.loads(line) for line in request_file.read_text().splitlines()]
        if request_file.exists()
        else []
    )
    # No capture endpoint, alternate writer, or lease-breaking operation is allowed.
    assert all(
        (r["method"] == "GET" and r["url"].endswith(("/api/health", "/api/nfl")))
        or (
            r["method"] == "POST" and "/api/pipeline/trigger?board_only=true&force=true" in r["url"]
        )
        for r in requests
    )
    return result, requests


def test_default_wait_survives_a_seventy_minute_writer(tmp_path: Path) -> None:
    result, requests = _run_refresh(tmp_path, busy_until=70 * 60)
    assert result.returncode == 0, result.stderr
    assert requests[-1]["elapsed"] >= 70 * 60
    assert '"status": "published"' in result.stdout
    assert "without bypassing the lock" in result.stderr


def test_operator_can_keep_a_shorter_bounded_wait(tmp_path: Path) -> None:
    result, requests = _run_refresh(tmp_path, busy_until=70 * 60, max_wait="600")
    assert result.returncode == 1
    assert "unavailable after 600s" in result.stderr
    assert requests[-1]["elapsed"] < 70 * 60
    assert '"status": "published"' not in result.stdout


def test_default_wait_is_bounded_for_a_writer_that_never_releases(tmp_path: Path) -> None:
    result, requests = _run_refresh(tmp_path, busy_until=100_000)
    assert result.returncode == 1
    assert "unavailable after 5400s" in result.stderr
    assert 5400 <= requests[-1]["elapsed"] < 5700
    assert '"status": "published"' not in result.stdout


def test_expected_release_is_rechecked_before_retrying(tmp_path: Path) -> None:
    result, requests = _run_refresh(tmp_path, health_mismatch_until=900)
    assert result.returncode == 0, result.stderr
    posts = [r for r in requests if r["method"] == "POST"]
    assert len(posts) == 1
    assert posts[0]["elapsed"] >= 900


def test_previous_worker_never_receives_the_refresh(tmp_path: Path) -> None:
    result, requests = _run_refresh(tmp_path, health_mismatch_until=100_000, max_wait="600")
    assert result.returncode == 1
    assert requests and all(r["method"] == "GET" for r in requests)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 503])
def test_nonconflict_errors_fail_without_retry_or_capture(tmp_path: Path, status: int) -> None:
    result, requests = _run_refresh(tmp_path, refresh_status=status)
    assert result.returncode == 1
    assert f"HTTP {status}" in result.stderr
    assert len(requests) == 2


@pytest.mark.parametrize(
    "field",
    [
        "status",
        "mode",
        "publication",
        "staking_policy",
        "zero_count",
        "run_id",
        "board_sha256",
        "malformed",
    ],
)
def test_success_requires_durable_pass_only_publication(tmp_path: Path, field: str) -> None:
    result, _ = _run_refresh(tmp_path, bad_field=field)
    assert result.returncode == 1
    assert "did not confirm durable publication" in result.stderr


def test_lost_response_without_new_board_fails_without_retrying_the_writer(
    tmp_path: Path,
) -> None:
    result, requests = _run_refresh(tmp_path, transport_error=True)
    assert result.returncode == 1
    assert "No board published by release" in result.stderr
    assert len([r for r in requests if r["method"] == "POST"]) == 1
    assert any(r["url"].endswith("/api/nfl") for r in requests)


def test_lost_response_succeeds_when_this_release_publishes_the_board(tmp_path: Path) -> None:
    result, requests = _run_refresh(tmp_path, transport_error=True, board_published="new")
    assert result.returncode == 0, result.stderr
    assert '"run_id": "TEST_ONLY_POLLED_RUN"' in result.stdout
    assert len([r for r in requests if r["method"] == "POST"]) == 1


@pytest.mark.parametrize("status", [502, 504])
def test_gateway_timeout_polls_for_publication(tmp_path: Path, status: int) -> None:
    result, _ = _run_refresh(tmp_path, refresh_status=status, board_published="new")
    assert result.returncode == 0, result.stderr
    assert '"status": "published"' in result.stdout


def test_board_from_a_previous_release_is_not_accepted(tmp_path: Path) -> None:
    result, _ = _run_refresh(tmp_path, transport_error=True, board_published="wrong_revision")
    assert result.returncode == 1
    assert "No board published by release" in result.stderr


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "word", " 90", "01"])
def test_invalid_timeout_is_rejected_before_http(tmp_path: Path, value: str) -> None:
    result, requests = _run_refresh(tmp_path, max_wait=value)
    assert result.returncode == 1
    assert "must be a positive integer" in result.stderr
    assert requests == []


def test_season_omission_and_override_keep_existing_semantics(tmp_path: Path) -> None:
    result, requests = _run_refresh(tmp_path / "default")
    assert result.returncode == 0, result.stderr
    assert "season=" not in requests[-1]["url"]
    result, requests = _run_refresh(tmp_path / "explicit", season="2026")
    assert result.returncode == 0, result.stderr
    assert requests[-1]["url"].endswith("&season=2026")


def test_pipeline_job_budget_exceeds_the_refresh_budget() -> None:
    source = (ROOT / "scripts/ado/refresh_release_board.sh").read_text()
    match = re.search(r"REFRESH_MAX_WAIT_SECONDS:-(\d+)", source)
    assert match is not None
    wait_seconds = int(match.group(1))
    assert wait_seconds == 5400
    pipeline = (ROOT / "azure-pipelines.yml").read_text()
    # Inspect the guarded deployment job without a YAML parser dependency.
    stage = pipeline.split("  - stage: verify_production\n", 1)[1].split("\n  - stage:", 1)[0]
    job = stage.split("      - deployment: verify_production\n", 1)[1]
    assert "environment: nfl-gbsv-dev" in job
    assert "strategy:" in job
    assert "runOnce:" in job
    budget = re.search(r"^        timeoutInMinutes: (\d+)$", job, re.MULTILINE)
    assert budget is not None
    assert int(budget.group(1)) * 60 >= wait_seconds + 1800
    assert "condition: succeeded('deploy_production')" in stage
    assert job.index("refresh_release_board.sh") < job.index("verify_postdeploy.sh")
    assert "continueOnError: true" not in job
    rollback = pipeline.split("  - stage: rollback_gate\n", 1)[1]
    assert "failed('verify_production')" in rollback
