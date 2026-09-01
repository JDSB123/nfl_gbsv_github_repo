import logging

from gbsv_nfl.logging_redact import RedactSecretsFilter, install_log_redaction, redact_text


def test_redact_odds_api_query_string() -> None:
    url = "HTTP Request: GET https://api.the-odds-api.com/v4/sports?apiKey=supersecretvalue123"
    redacted = redact_text(url)
    assert "supersecretvalue123" not in redacted
    assert "apiKey=REDACTED" in redacted


def test_redact_visual_crossing_key_query() -> None:
    url = "https://weather.visualcrossing.com/x?key=abc123secret&timezone=Z"
    redacted = redact_text(url)
    assert "abc123secret" not in redacted
    assert "key=REDACTED" in redacted


def test_filter_redacts_httpx_url_args() -> None:
    record = logging.LogRecord(
        name="httpx",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="HTTP Request: GET %s",
        args=("https://api.the-odds-api.com/v4/sports?apiKey=supersecretvalue123",),
        exc_info=None,
    )
    assert RedactSecretsFilter().filter(record) is True
    rendered = record.getMessage()
    assert "supersecretvalue123" not in rendered
    assert "REDACTED" in rendered


def test_install_raises_httpx_logger_level() -> None:
    install_log_redaction()
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING
