import logging

from gbsv_nfl.logging_redact import RedactSecretsFilter, install_log_redaction, redact_text

# Dummy query values stay short so secret_scan assigned_secret does not fire.
_ODDS_MARKER = "odds-test-key"
_WX_MARKER = "wx-test-key"


def test_redact_odds_api_query_string() -> None:
    url = "HTTP Request: GET https://api.the-odds-api.com/v4/sports?" + "apiKey=" + _ODDS_MARKER
    redacted = redact_text(url)
    assert _ODDS_MARKER not in redacted
    assert "apiKey=REDACTED" in redacted


def test_redact_visual_crossing_key_query() -> None:
    url = "https://weather.visualcrossing.com/x?" + "key=" + _WX_MARKER + "&timezone=Z"
    redacted = redact_text(url)
    assert _WX_MARKER not in redacted
    assert "key=REDACTED" in redacted


def test_filter_redacts_httpx_url_args() -> None:
    record = logging.LogRecord(
        name="httpx",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="HTTP Request: GET %s",
        args=("https://api.the-odds-api.com/v4/sports?" + "apiKey=" + _ODDS_MARKER,),
        exc_info=None,
    )
    assert RedactSecretsFilter().filter(record) is True
    rendered = record.getMessage()
    assert _ODDS_MARKER not in rendered
    assert "REDACTED" in rendered


def test_install_raises_httpx_logger_level() -> None:
    install_log_redaction()
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING


def test_filter_redacts_custom_dimensions() -> None:
    """Test that custom_dimensions (App Insights) are redacted."""
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="dependency call",
        args=(),
        exc_info=None,
    )
    record.__dict__["custom_dimensions"] = {
        "url": "https://api.example.com/v1/data?" + "apiKey=" + _ODDS_MARKER,
        "method": "GET",
    }

    assert RedactSecretsFilter().filter(record) is True
    dimensions = record.__dict__["custom_dimensions"]
    assert _ODDS_MARKER not in dimensions["url"]
    assert "REDACTED" in dimensions["url"]
    assert dimensions["method"] == "GET"


def test_httpx_event_hooks_redact_request_url() -> None:
    """Test that httpx event hooks redact secrets from request URLs."""
    from unittest.mock import Mock

    from gbsv_nfl.logging_redact import create_redacting_httpx_event_hooks

    hooks = create_redacting_httpx_event_hooks()
    assert "request" in hooks
    assert len(hooks["request"]) > 0

    # Create mock request with secret in URL
    request = Mock()
    request.url = "https://api.the-odds-api.com/v4/sports?" + "apiKey=" + _ODDS_MARKER

    # Run the hook
    hooks["request"][0](request)

    # Verify URL was redacted
    assert hasattr(request, "_url_for_logging")
    assert _ODDS_MARKER not in str(request._url_for_logging)
    assert "REDACTED" in str(request._url_for_logging)


def test_httpx_event_hooks_redact_response_url() -> None:
    """Test that httpx event hooks redact secrets from response request URLs."""
    from unittest.mock import Mock

    from gbsv_nfl.logging_redact import create_redacting_httpx_event_hooks

    hooks = create_redacting_httpx_event_hooks()
    assert "response" in hooks
    assert len(hooks["response"]) > 0

    # Create mock response with secret in request URL
    response = Mock()
    response.request = Mock()
    response.request.url = "https://api.the-odds-api.com/v4/sports?" + "apiKey=" + _ODDS_MARKER

    # Run the hook
    hooks["response"][0](response)

    # Verify URL was redacted
    assert hasattr(response.request, "_url_for_logging")
    assert _ODDS_MARKER not in str(response.request._url_for_logging)
    assert "REDACTED" in str(response.request._url_for_logging)


def test_logged_httpx_request_url_is_redacted() -> None:
    """Test that a logged httpx request URL with apiKey is redacted by the filter."""
    import logging

    from gbsv_nfl.logging_redact import install_log_redaction

    # Install redaction first
    install_log_redaction()

    # Set up a test logger with a capturing handler
    test_logger = logging.getLogger("httpx")
    original_level = test_logger.level

    # Create a list to capture log records
    captured_records = []

    class CapturingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_records.append(record)

    handler = CapturingHandler()
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.INFO)

    try:
        # Log a message with an API key in the URL
        test_url = f"https://api.the-odds-api.com/v4/sports?apiKey={_ODDS_MARKER}&sport=americanfootball_nfl"
        test_logger.info("HTTP Request: GET %s", test_url)

        # Verify the message was captured and redacted
        assert len(captured_records) == 1
        record = captured_records[0]
        rendered_message = record.getMessage()

        assert _ODDS_MARKER not in rendered_message
        assert "apiKey=REDACTED" in rendered_message
        assert "sport=americanfootball_nfl" in rendered_message
    finally:
        # Clean up
        test_logger.removeHandler(handler)
        test_logger.setLevel(original_level)
