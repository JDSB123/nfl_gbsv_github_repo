"""Redact provider secrets from log records before they reach App Insights."""

from __future__ import annotations

import logging
import re
from typing import Any

_SECRET_QUERY = re.compile(
    r"(?i)((?:api[_-]?key|access_token|token|password|sig|sharedaccesskey)=)[^&\s\"']+"
)
_KEY_QUERY = re.compile(r"(?i)([?&]key=)[^&\s\"']+")


def redact_text(value: str) -> str:
    redacted = _SECRET_QUERY.sub(r"\1REDACTED", value)
    return _KEY_QUERY.sub(r"\1REDACTED", redacted)


def redact_any(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, bytes):
        try:
            decoded = value.decode("utf-8")
        except UnicodeDecodeError:
            return value
        redacted = redact_text(decoded)
        return redacted.encode("utf-8") if redacted != decoded else value
    text = str(value)
    redacted = redact_text(text)
    return redacted if redacted != text else value


class RedactSecretsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_any(record.msg)
        if isinstance(record.args, dict):
            record.args = {key: redact_any(item) for key, item in record.args.items()}
        elif record.args:
            record.args = tuple(redact_any(item) for item in record.args)
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text)
        # Redact custom_dimensions for App Insights structured logging
        if hasattr(record, "__dict__") and "custom_dimensions" in record.__dict__:
            dimensions = record.__dict__["custom_dimensions"]
            if isinstance(dimensions, dict):
                record.__dict__["custom_dimensions"] = {
                    key: redact_any(value) for key, value in dimensions.items()
                }
        return True


def install_log_redaction() -> None:
    """Install log redaction filters on root, httpx, httpcore, urllib3, and azure loggers."""
    filt = RedactSecretsFilter()

    # Install on httpx and httpcore (with warning level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").addFilter(filt)
    logging.getLogger("httpcore").addFilter(filt)

    # Install on urllib3 (used by requests/httpx)
    logging.getLogger("urllib3").addFilter(filt)

    # Install on azure SDK loggers
    logging.getLogger("azure").addFilter(filt)
    logging.getLogger("azure.core").addFilter(filt)
    logging.getLogger("azure.core.pipeline").addFilter(filt)

    # Install on root logger and all its handlers
    root = logging.getLogger()
    if not any(isinstance(existing, RedactSecretsFilter) for existing in root.filters):
        root.addFilter(filt)
    for handler in root.handlers:
        if not any(isinstance(existing, RedactSecretsFilter) for existing in handler.filters):
            handler.addFilter(filt)


def create_redacting_httpx_event_hooks() -> dict[str, list[Any]]:
    """Create httpx event hooks that redact secrets from request/response logs.

    Returns:
        Event hooks dict suitable for httpx.Client(event_hooks=...)
    """

    def redact_request(request: Any) -> None:
        """Redact secrets from request URL before logging."""
        if hasattr(request, "url"):
            original_url = str(request.url)
            redacted_url = redact_text(original_url)
            if redacted_url != original_url:
                # Replace the URL to prevent secrets from appearing in logs
                # Note: This only affects logging, not the actual request
                request._url_for_logging = redacted_url

    def redact_response(response: Any) -> None:
        """Redact secrets from response representation before logging."""
        if hasattr(response, "request") and hasattr(response.request, "url"):
            original_url = str(response.request.url)
            redacted_url = redact_text(original_url)
            if redacted_url != original_url:
                response.request._url_for_logging = redacted_url

    return {
        "request": [redact_request],
        "response": [redact_response],
    }
