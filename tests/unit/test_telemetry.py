"""Tests for telemetry integration and dependency tracking."""

from unittest.mock import MagicMock, patch

import httpx
import pytest

from gbsv_nfl.telemetry import (
    DependencyTrackingTransport,
    create_instrumented_client,
    create_resilient_instrumented_client,
    log_quota_metric,
)


def test_dependency_tracking_transport_logs_success() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_response = httpx.Response(200, request=httpx.Request("GET", "https://example.com"))
    mock_transport.handle_request.return_value = mock_response

    transport = DependencyTrackingTransport(mock_transport)
    request = httpx.Request("GET", "https://example.com")
    
    with patch("gbsv_nfl.telemetry.logger") as mock_logger:
        response = transport.handle_request(request)
        
        assert response.status_code == 200
        # Should log at INFO level for success
        assert mock_logger.log.called or mock_logger.info.called


def test_dependency_tracking_transport_logs_failure() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_response = httpx.Response(503, request=httpx.Request("GET", "https://example.com"))
    mock_transport.handle_request.return_value = mock_response

    transport = DependencyTrackingTransport(mock_transport)
    request = httpx.Request("GET", "https://example.com")
    
    with patch("gbsv_nfl.telemetry.logger") as mock_logger:
        response = transport.handle_request(request)
        
        assert response.status_code == 503
        # Should log at WARNING level for non-2xx
        assert mock_logger.log.called or mock_logger.warning.called


def test_dependency_tracking_transport_logs_exception() -> None:
    mock_transport = MagicMock(spec=httpx.HTTPTransport)
    mock_transport.handle_request.side_effect = httpx.TimeoutException("timeout")

    transport = DependencyTrackingTransport(mock_transport)
    request = httpx.Request("GET", "https://example.com")
    
    with patch("gbsv_nfl.telemetry.logger") as mock_logger:
        with pytest.raises(httpx.TimeoutException):
            transport.handle_request(request)
        
        # Should still log the failed dependency
        assert mock_logger.log.called or mock_logger.warning.called


def test_log_quota_metric_the_odds_api() -> None:
    headers = {
        "x-requests-remaining": "1234",
        "x-requests-used": "567",
    }
    
    with patch("gbsv_nfl.telemetry.logger") as mock_logger:
        log_quota_metric("the_odds_api", headers)
        
        # Should log both metrics
        assert mock_logger.info.call_count >= 2


def test_log_quota_metric_handles_missing_headers() -> None:
    headers: dict[str, str] = {}
    
    with patch("gbsv_nfl.telemetry.logger") as mock_logger:
        log_quota_metric("the_odds_api", headers)
        
        # Should not crash, but won't log metrics
        assert mock_logger.info.call_count == 0


def test_log_quota_metric_handles_invalid_values() -> None:
    headers = {
        "x-requests-remaining": "not-a-number",
    }
    
    with patch("gbsv_nfl.telemetry.logger"):
        log_quota_metric("the_odds_api", headers)
        
        # Should not crash on invalid value
        assert True


def test_create_instrumented_client() -> None:
    client = create_instrumented_client(timeout=10.0)
    assert isinstance(client, httpx.Client)
    assert isinstance(client._transport, DependencyTrackingTransport)
    client.close()


def test_create_resilient_instrumented_client() -> None:
    client = create_resilient_instrumented_client(timeout=10.0, max_retries=2)
    assert isinstance(client, httpx.Client)
    # Transport should be RetryTransport wrapping DependencyTrackingTransport
    from gbsv_nfl.http_retry import RetryTransport
    assert isinstance(client._transport, RetryTransport)
    client.close()


def test_dependency_tracking_without_appinsights() -> None:
    """Ensure dependency tracking works even without App Insights configured."""
    with patch.dict("os.environ", {}, clear=True):
        mock_transport = MagicMock(spec=httpx.HTTPTransport)
        mock_response = httpx.Response(200, request=httpx.Request("GET", "https://example.com"))
        mock_transport.handle_request.return_value = mock_response

        transport = DependencyTrackingTransport(mock_transport)
        request = httpx.Request("GET", "https://example.com")
        
        # Should not raise even without App Insights
        response = transport.handle_request(request)
        assert response.status_code == 200
