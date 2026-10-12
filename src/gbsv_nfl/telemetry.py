"""Application Insights telemetry integration for dependency tracking and metrics.

Provides:
- Dependency tracking for outbound HTTP calls
- Custom metric logging for quota/usage headers
- Structured logging integration
"""

import logging
import os
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Azure Monitor environment variable that signals App Insights is available
APPINSIGHTS_CONNECTION_STRING_VAR = "APPLICATIONINSIGHTS_CONNECTION_STRING"


def is_appinsights_enabled() -> bool:
    """Check if Application Insights is configured."""
    return bool(os.environ.get(APPINSIGHTS_CONNECTION_STRING_VAR))


class DependencyTrackingTransport(httpx.BaseTransport):
    """HTTP transport wrapper that logs dependencies to Application Insights.

    When APPLICATIONINSIGHTS_CONNECTION_STRING is set, logs each outbound
    HTTP request as a dependency with duration, status, and URL.

    Always logs to standard Python logger for observability, regardless of
    App Insights availability.
    """

    def __init__(self, wrapped: httpx.BaseTransport) -> None:
        self._wrapped = wrapped
        self._appinsights_available = is_appinsights_enabled()
        self._tracer: Any = None
        self._azure_handler: Any = None
        if self._appinsights_available:
            try:
                # Import opencensus only when App Insights is configured
                from opencensus.ext.azure.log_exporter import (
                    AzureLogHandler,  # type: ignore[import-untyped,unused-ignore]
                )
                from opencensus.trace import (
                    config_integration,  # type: ignore[import-untyped,unused-ignore]
                )
                from opencensus.trace.samplers import (
                    AlwaysOnSampler,  # type: ignore[import-untyped,unused-ignore]
                )
                from opencensus.trace.tracer import (
                    Tracer,  # type: ignore[import-untyped,unused-ignore]
                )

                config_integration.trace_integrations(["logging", "requests"])
                self._tracer = Tracer(sampler=AlwaysOnSampler())
                self._azure_handler = AzureLogHandler()
            except ImportError:
                logger.warning(
                    "App Insights enabled but opencensus-ext-azure not available; "
                    "dependency tracking will be logged but not exported"
                )
                self._appinsights_available = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        start_time = time.time()
        exception_raised = None
        response = None

        try:
            response = self._wrapped.handle_request(request)
            return response
        except Exception as error:
            exception_raised = error
            raise
        finally:
            duration_ms = (time.time() - start_time) * 1000
            success = exception_raised is None and (
                response is not None and 200 <= response.status_code < 400
            )
            status_code = response.status_code if response is not None else None

            self._log_dependency(
                request=request,
                status_code=status_code,
                duration_ms=duration_ms,
                success=success,
                exception=exception_raised,
            )

    def _log_dependency(
        self,
        request: httpx.Request,
        status_code: int | None,
        duration_ms: float,
        success: bool,
        exception: Exception | None,
    ) -> None:
        """Log HTTP dependency to both standard logger and App Insights."""
        # Always log to standard logger
        log_level = logging.INFO if success else logging.WARNING
        status_text = str(status_code) if status_code else "error"
        logger.log(
            log_level,
            "HTTP dependency: %s %s -> %s (%.2fms)",
            request.method,
            request.url,
            status_text,
            duration_ms,
        )

        # Export to App Insights if available
        if self._appinsights_available:
            try:
                # Log structured dependency event
                dependency_data = {
                    "type": "HTTP",
                    "target": str(request.url.host),
                    "name": f"{request.method} {request.url.path}",
                    "data": str(request.url),
                    "duration": duration_ms,
                    "resultCode": status_code,
                    "success": success,
                }
                if exception:
                    dependency_data["exception"] = type(exception).__name__

                logger.info(
                    "dependency",
                    extra={"custom_dimensions": dependency_data},
                )
            except Exception:
                logger.exception("Failed to log dependency to App Insights")

    def close(self) -> None:
        self._wrapped.close()


def log_quota_metric(provider: str, headers: httpx.Headers | dict[str, str]) -> None:
    """Extract and log quota/usage metrics from provider response headers.

    Args:
        provider: Provider name (e.g., "the_odds_api")
        headers: HTTP response headers
    """
    if provider == "the_odds_api":
        remaining = headers.get("x-requests-remaining")
        used = headers.get("x-requests-used")

        if remaining:
            try:
                value = int(remaining)
                logger.info(
                    "quota_metric",
                    extra={
                        "custom_dimensions": {
                            "provider": provider,
                            "metric": "requests_remaining",
                            "value": value,
                        }
                    },
                )
                # Also log as standard message for local/non-AppInsights visibility
                logger.info("Quota: %s requests_remaining=%d", provider, value)
            except ValueError:
                pass

        if used:
            try:
                value = int(used)
                logger.info(
                    "quota_metric",
                    extra={
                        "custom_dimensions": {
                            "provider": provider,
                            "metric": "requests_used",
                            "value": value,
                        }
                    },
                )
                logger.info("Quota: %s requests_used=%d", provider, value)
            except ValueError:
                pass


def check_quota_guardrails(
    provider: str,
    headers: httpx.Headers | dict[str, str],
    warning_threshold: int = 1000,
    stop_threshold: int = 100,
) -> tuple[bool, str | None]:
    """Check quota guardrails and return (should_continue, reason).

    Returns:
        (True, None) if quota is healthy
        (True, "warning message") if below warning threshold but can continue
        (False, "stop message") if below stop threshold
    """
    if provider == "the_odds_api":
        remaining = headers.get("x-requests-remaining")
        if remaining:
            try:
                value = int(remaining)
                if value < stop_threshold:
                    msg = (
                        f"Quota critical: {value} requests remaining (threshold: {stop_threshold})"
                    )
                    logger.error(msg)
                    return False, msg
                if value < warning_threshold:
                    msg = (
                        f"Quota warning: {value} requests remaining "
                        f"(threshold: {warning_threshold})"
                    )
                    logger.warning(msg)
                    return True, msg
                return True, None
            except ValueError:
                pass
    return True, None


def create_instrumented_client(
    *,
    timeout: float = 30.0,
    **kwargs: Any,
) -> httpx.Client:
    """Create an httpx.Client with dependency tracking.

    Wraps the transport to log all outbound HTTP calls as dependencies.
    """
    base_transport = httpx.HTTPTransport()
    instrumented_transport = DependencyTrackingTransport(base_transport)
    return httpx.Client(transport=instrumented_transport, timeout=timeout, **kwargs)


def create_resilient_instrumented_client(
    *,
    timeout: float = 30.0,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 32.0,
    jitter_factor: float = 0.25,
    retry_non_idempotent: bool = False,
    **kwargs: Any,
) -> httpx.Client:
    """Create an httpx.Client with both retry logic and dependency tracking.

    Combines RetryTransport and DependencyTrackingTransport for full
    observability and resilience. Also installs event hooks to redact secrets
    from request/response URLs before logging.
    """
    from gbsv_nfl.http_retry import RetryTransport
    from gbsv_nfl.logging_redact import create_redacting_httpx_event_hooks

    base_transport = httpx.HTTPTransport()
    instrumented_transport = DependencyTrackingTransport(base_transport)
    retry_transport = RetryTransport(
        instrumented_transport,
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter_factor=jitter_factor,
        retry_non_idempotent=retry_non_idempotent,
    )

    # Merge user-provided event hooks with redacting hooks
    event_hooks = kwargs.pop("event_hooks", {})
    redacting_hooks = create_redacting_httpx_event_hooks()
    for event_type, hooks_list in redacting_hooks.items():
        event_hooks.setdefault(event_type, []).extend(hooks_list)

    return httpx.Client(
        transport=retry_transport,
        timeout=timeout,
        event_hooks=event_hooks,
        **kwargs,
    )
