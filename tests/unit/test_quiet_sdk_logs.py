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
