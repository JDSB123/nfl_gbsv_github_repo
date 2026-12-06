"""Log alerts stay in sync with the log tags and timer names the app actually emits."""

from __future__ import annotations

import re
from pathlib import Path

from gbsv_nfl.pipeline.feature_health import ALERT_LOG_TAG

ROOT = Path(__file__).resolve().parents[2]
BICEP = (ROOT / "infra" / "log_alerts.bicep").read_text(encoding="utf-8")
APP = (ROOT / "function_app.py").read_text(encoding="utf-8")


def test_single_email_action_group() -> None:
    assert BICEP.count("Microsoft.Insights/actionGroups@") == 1
    assert "jb@greenbiercapital.com" in BICEP


def test_feature_health_alert_matches_log_tag() -> None:
    assert ALERT_LOG_TAG == "FEATURE_HEALTH_ALERT"
    assert f"has \\'{ALERT_LOG_TAG}\\'" in BICEP


def test_timer_alert_covers_every_timer_function() -> None:
    names = re.findall(r"@app\.timer_trigger\([^)]*\)\s*(?:@[^\n]*\n\s*)*def (\w+)", APP, re.S)
    assert names, "no timer functions found"
    for name in names:
        assert name.endswith("_timer") or f"\\'{name}\\'" in BICEP, name


def test_oom_alert_matches_exit_137_text() -> None:
    assert "exited with code 137" in BICEP


def test_model_lifecycle_alerts_match_emitted_log_text() -> None:
    from gbsv_nfl.tracking import model_health

    health = (ROOT / "src/gbsv_nfl/tracking/model_health.py").read_text(encoding="utf-8")
    batch = (ROOT / "src/gbsv_nfl/batch_job.py").read_text(encoding="utf-8")
    post_game = (ROOT / "src/gbsv_nfl/pipeline/post_game.py").read_text(encoding="utf-8")
    for name in (
        "nfl-gbsv-model-health-breach",
        "nfl-gbsv-model-refit-failed",
        "nfl-gbsv-stale-board-odds",
        "nfl-gbsv-ledger-grading-failed",
    ):
        assert f"name: '{name}'" in BICEP
    assert model_health.LOG_TAG == "MODEL_HEALTH:" and "status=BREACH" in BICEP
    assert '"MODEL_HEALTH_FAILED: %s"' in APP and "MODEL_HEALTH_FAILED" in BICEP
    assert '"MODEL_REFIT_FAILED: error=%s"' in APP and "MODEL_REFIT_FAILED" in BICEP
    assert "BATCH_JOB_FAILED kind=%s" in batch and "kind=refit" in BICEP
    for code in (
        "STALE_BOARD",
        "STALE_ODDS",
        "NO_BOARD",
        "FG_GRADING_LAG",
        "PERIOD_GRADING_LAG",
        "LEDGER_UNAVAILABLE",
    ):
        assert f'"{code}"' in health and f"\\'{code}\\'" in BICEP
    for text in ("Period grading failed", "Period grading scan failed"):
        assert text in post_game and text in BICEP
    assert "POST_GAME_ENRICHMENT_TIMER failed" in APP


def _deploy_job(text: str, job: str) -> str:
    start = text.index(f"\n  {job}:\n")
    nxt = re.search(r"\n  [a-z][a-z0-9-]*:\n", text[start + 1 :])
    return text[start : start + 1 + nxt.start()] if nxt else text[start:]


def test_ci_compiles_log_alerts_and_deploy_applies_it_with_kill_switch() -> None:
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "az bicep build --file infra/log_alerts.bicep" in ci
    deploy = (ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8")
    batch = _deploy_job(deploy, "batch")
    assert deploy.count("-f infra/log_alerts.bicep") == 1 and "-f infra/log_alerts.bicep" in batch
    steps = batch.split("\n      - ")
    names = [st.split("\n", 1)[0] for st in steps]
    jobs_step = names.index("name: Build image and deploy registry, environment and jobs (Bicep)")
    alerts = names.index("name: Apply Log Analytics alert rules (Bicep)")
    assert alerts == jobs_step + 1  # right after deploy_batch_jobs.sh
    assert any("uses: azure/login@" in st for st in steps[:alerts])  # same OIDC login
    step = steps[alerts]
    assert "if: ${{ vars.NFL_ALERTS_DEPLOY_ENABLED != 'false' }}" in step
    assert "set -euo pipefail" in step and "|| true" not in step
    assert "continue-on-error" not in step
    assert "az deployment group create" in step
    assert "-g nfl_gbsv_v1.26_az_rg" in step  # fixed RG, never a variable target
    assert "-f infra/log_alerts.bicep" in step
    assert '-n "nfl-log-alerts-${GITHUB_SHA::8}"' in step
    assert "${{" not in step.split("run:", 1)[1]  # no expression-interpolated target
    for script in ("deploy_production.sh", "deploy_batch_jobs.sh"):
        assert "log_alerts" not in (ROOT / "scripts/ado" / script).read_text(encoding="utf-8")


def test_odds_database_storage_alert_pages_before_the_cap() -> None:
    assert "name: 'nfl-gbsv-odds-db-storage-90pct'" in BICEP
    assert "metricName: 'storage_percent'" in BICEP and "threshold: 90" in BICEP
    assert "name: 'gbsv-nfl-observations'" not in BICEP  # referenced via the param default
    assert "param sqlDatabaseName string = 'gbsv-nfl-observations'" in BICEP
    assert "actionGroupId: actionGroup.id" in BICEP
