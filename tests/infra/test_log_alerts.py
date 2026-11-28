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
