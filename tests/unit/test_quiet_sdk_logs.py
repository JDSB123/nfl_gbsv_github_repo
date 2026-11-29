"""The Function App quiets Azure SDK request logging so sampling keeps app traces."""

import logging

import function_app


def test_azure_sdk_http_and_identity_logs_are_warning_and_above() -> None:
    assert "azure.core.pipeline.policies.http_logging_policy" in function_app.NOISY_SDK_LOGGERS
    for name in function_app.NOISY_SDK_LOGGERS:
        logger = logging.getLogger(name)
        assert logger.level == logging.WARNING
        assert not logger.isEnabledFor(logging.INFO)
        assert logger.isEnabledFor(logging.WARNING)


def test_application_loggers_are_not_touched() -> None:
    """Only the SDK loggers are raised; app loggers keep inheriting the host's level."""
    for name in ("gbsv_nfl", "gbsv_nfl.pipeline.post_game", "function_app", "azure"):
        assert logging.getLogger(name).level == logging.NOTSET


def test_importing_function_app_keeps_the_root_level() -> None:
    """A fresh import must not raise the root logger (app INFO logs inherit from it)."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import logging; logging.getLogger().setLevel(logging.INFO); "
        "import function_app; "
        "assert logging.getLogger().level == logging.INFO, logging.getLogger().level; "
        "assert logging.getLogger('gbsv_nfl.pipeline.post_game').isEnabledFor(logging.INFO)"
    )
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
