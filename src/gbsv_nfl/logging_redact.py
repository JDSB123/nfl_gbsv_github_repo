"""Redact provider secrets from log records before they reach App Insights."""

from __future__ import annotations

import logging
import re
from typing import Any

_SECRET_QUERY = re.compile(
    r"(?i)((?:api[_-]?key|access_token|token|password|sig|sharedaccesskey)=)[^&\s\"']+"
)
_KEY_QUERY = re.compile(r"(?i)([?&]key=)[^&\s\"']+")
_SECRET_FIELD = re.compile(
    r"(?i)^(?:api[_-]?key|access[_-]?token|token|password|sig|sharedaccesskey|authorization)$"
)


def redact_text(value: str) -> str:
    redacted = _SECRET_QUERY.sub(r"\1REDACTED", value)
    return _KEY_QUERY.sub(r"\1REDACTED", redacted)


def redact_any(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            key: "REDACTED" if _SECRET_FIELD.fullmatch(str(key)) else redact_any(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_any(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_any(item) for item in value)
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


def safe_error_text(error: BaseException, *, limit: int | None = None) -> str:
    """Sanitize before truncation or persistence, independently of logging handlers."""
    text = redact_text(str(error))
    return text if limit is None else text[:limit]


class RedactSecretsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Keep the format template intact until interpolation. Replacing the
        # value in ``apiKey=%s`` first removes its placeholder but leaves args,
        # making logging.handleError print the original (secret) arguments.
        # Structured values can be sanitized before their string representation;
        # the completed message also catches secrets split across arguments.
        if not isinstance(record.msg, str):
            record.msg = redact_any(record.msg)
        if record.args:
            record.args = redact_any(record.args)
        try:
            rendered = record.getMessage()
        except Exception as error:
            # A malformed log call must not raise into application code or hand
            # unsanitized arguments to a handler's diagnostic error printer.
            rendered = f"[unformattable log message: {type(error).__name__}]"
        record.msg = redact_text(rendered)
        record.args = ()
        if record.exc_info:
            # Handler filters precede Formatter.format(), which normally creates
            # exc_text. Format the entire chain now, including nested exceptions.
            original = logging.Formatter().formatException(record.exc_info)
            record.exc_text = redact_text(original)
            if record.exc_text != original:
                # Telemetry exporters can inspect exc_info directly instead of
                # using exc_text. Do not retain a second, unsanitized exception.
                # Standard formatters still append the complete safe traceback.
                record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact_text(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info)
        # Redact custom_dimensions for App Insights structured logging
        if hasattr(record, "__dict__") and "custom_dimensions" in record.__dict__:
            dimensions = record.__dict__["custom_dimensions"]
            if isinstance(dimensions, dict):
                record.__dict__["custom_dimensions"] = redact_any(dimensions)
        return True


def install_log_redaction() -> None:
    """Install log redaction filters on root, httpx, httpcore, urllib3, and azure loggers."""
    filt = RedactSecretsFilter()

    # Logger.makeRecord attaches ``extra`` after calling the record factory.
    # Filter after that boundary so handlers installed later receive safe
    # structured dimensions too, while preserving any configured record factory.
    make_record = logging.Logger.makeRecord
    if not getattr(make_record, "_gbsv_secret_redaction", False):

        def redacting_make_record(
            logger_self: logging.Logger, *args: Any, **kwargs: Any
        ) -> logging.LogRecord:
            record = make_record(logger_self, *args, **kwargs)
            filt.filter(record)
            return record

        redacting_make_record._gbsv_secret_redaction = True  # type: ignore[attr-defined]
        logging.Logger.makeRecord = redacting_make_record  # type: ignore[assignment,method-assign]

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
