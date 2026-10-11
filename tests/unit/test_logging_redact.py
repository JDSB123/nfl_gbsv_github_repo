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
