"""Tests for HTTP retry logic with bounded attempts and exponential backoff."""

import time
from unittest.mock import MagicMock

import httpx
import pytest

from gbsv_nfl.http_retry import (
    RETRIABLE_STATUS_CODES,
    RetryTransport,
    create_resilient_client,
)


def test_retry_transport_retries_429() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    responses = [
        httpx.Response(429, request=httpx.Request("GET", "https://example.com")),
        httpx.Response(200, request=httpx.Request("GET", "https://example.com")),
    ]
    mock_transport.handle_request.side_effect = responses

    transport = RetryTransport(mock_transport, max_retries=1, base_delay=0.01)
    request = httpx.Request("GET", "https://example.com")
    response = transport.handle_request(request)

    assert response.status_code == 200
    assert mock_transport.handle_request.call_count == 2


def test_retry_transport_retries_503() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    responses = [
        httpx.Response(503, request=httpx.Request("GET", "https://example.com")),
        httpx.Response(200, request=httpx.Request("GET", "https://example.com")),
    ]
    mock_transport.handle_request.side_effect = responses

    transport = RetryTransport(mock_transport, max_retries=1, base_delay=0.01)
    request = httpx.Request("GET", "https://example.com")
    response = transport.handle_request(request)

    assert response.status_code == 200
    assert mock_transport.handle_request.call_count == 2


def test_retry_transport_respects_max_retries() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_transport.handle_request.return_value = httpx.Response(
        429, request=httpx.Request("GET", "https://example.com")
    )

    transport = RetryTransport(mock_transport, max_retries=2, base_delay=0.01)
    request = httpx.Request("GET", "https://example.com")
    response = transport.handle_request(request)

    assert response.status_code == 429
    # 1 original + 2 retries = 3 total
    assert mock_transport.handle_request.call_count == 3


def test_retry_transport_does_not_retry_post_by_default() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_transport.handle_request.return_value = httpx.Response(
        429, request=httpx.Request("POST", "https://example.com")
    )

    transport = RetryTransport(mock_transport, max_retries=2, base_delay=0.01)
    request = httpx.Request("POST", "https://example.com")
    response = transport.handle_request(request)

    assert response.status_code == 429
    # No retry for POST
    assert mock_transport.handle_request.call_count == 1


def test_retry_transport_retries_post_when_allowed() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    responses = [
        httpx.Response(503, request=httpx.Request("POST", "https://example.com")),
        httpx.Response(200, request=httpx.Request("POST", "https://example.com")),
    ]
    mock_transport.handle_request.side_effect = responses

    transport = RetryTransport(
        mock_transport, max_retries=1, base_delay=0.01, retry_non_idempotent=True
    )
    request = httpx.Request("POST", "https://example.com")
    response = transport.handle_request(request)

    assert response.status_code == 200
    assert mock_transport.handle_request.call_count == 2


def test_retry_transport_respects_retry_after_header() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    responses = [
        httpx.Response(
            429,
            headers={"retry-after": "0.05"},
            request=httpx.Request("GET", "https://example.com"),
        ),
        httpx.Response(200, request=httpx.Request("GET", "https://example.com")),
    ]
    mock_transport.handle_request.side_effect = responses

    transport = RetryTransport(mock_transport, max_retries=1, base_delay=0.01)
    request = httpx.Request("GET", "https://example.com")

    start = time.time()
    response = transport.handle_request(request)
    elapsed = time.time() - start

    assert response.status_code == 200
    # Should wait ~0.05s per Retry-After
    assert elapsed >= 0.04


def test_retry_transport_retries_timeout_exception() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_transport.handle_request.side_effect = [
        httpx.TimeoutException("timeout"),
        httpx.Response(200, request=httpx.Request("GET", "https://example.com")),
    ]

    transport = RetryTransport(mock_transport, max_retries=1, base_delay=0.01)
    request = httpx.Request("GET", "https://example.com")
    response = transport.handle_request(request)

    assert response.status_code == 200
    assert mock_transport.handle_request.call_count == 2


def test_retry_transport_does_not_retry_timeout_for_post() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_transport.handle_request.side_effect = httpx.TimeoutException("timeout")

    transport = RetryTransport(mock_transport, max_retries=2, base_delay=0.01)
    request = httpx.Request("POST", "https://example.com")

    with pytest.raises(httpx.TimeoutException):
        transport.handle_request(request)

    # No retry for POST
    assert mock_transport.handle_request.call_count == 1


def test_retry_transport_does_not_retry_404() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_transport.handle_request.return_value = httpx.Response(
        404, request=httpx.Request("GET", "https://example.com")
    )

    transport = RetryTransport(mock_transport, max_retries=2, base_delay=0.01)
    request = httpx.Request("GET", "https://example.com")
    response = transport.handle_request(request)

    assert response.status_code == 404
    # No retry for non-retriable status
    assert mock_transport.handle_request.call_count == 1


def test_create_resilient_client() -> None:
    client = create_resilient_client(timeout=10.0, max_retries=2)
    assert isinstance(client, httpx.Client)
    assert isinstance(client._transport, RetryTransport)
    client.close()


def test_retry_transport_exponential_backoff() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_transport.handle_request.return_value = httpx.Response(
        429, request=httpx.Request("GET", "https://example.com")
    )

    transport = RetryTransport(
        mock_transport, max_retries=2, base_delay=0.02, jitter_factor=0.0
    )
    request = httpx.Request("GET", "https://example.com")

    start = time.time()
    response = transport.handle_request(request)
    elapsed = time.time() - start

    assert response.status_code == 429
    # Should wait 0.02 (1st retry) + 0.04 (2nd retry) = ~0.06s total
    assert elapsed >= 0.05


def test_retry_transport_validates_parameters() -> None:
    base = httpx.HTTPTransport()
    
    with pytest.raises(ValueError, match="max_retries must be non-negative"):
        RetryTransport(base, max_retries=-1)
    
    with pytest.raises(ValueError, match="base_delay must be positive"):
        RetryTransport(base, base_delay=0)
    
    with pytest.raises(ValueError, match="max_delay must be >= base_delay"):
        RetryTransport(base, base_delay=10.0, max_delay=5.0)
    
    with pytest.raises(ValueError, match="jitter_factor must be in"):
        RetryTransport(base, jitter_factor=1.5)


def test_all_retriable_status_codes_are_retried() -> None:
    """Ensure all documented retriable codes trigger retry."""
    for status_code in RETRIABLE_STATUS_CODES:
        mock_transport = MagicMock(spec=httpx.HTTPTransport)
        responses = [
            httpx.Response(status_code, request=httpx.Request("GET", "https://example.com")),
            httpx.Response(200, request=httpx.Request("GET", "https://example.com")),
        ]
        mock_transport.handle_request.side_effect = responses

        transport = RetryTransport(mock_transport, max_retries=1, base_delay=0.01)
        request = httpx.Request("GET", "https://example.com")
        response = transport.handle_request(request)

        assert response.status_code == 200, f"Status {status_code} should be retried"
        assert mock_transport.handle_request.call_count == 2
