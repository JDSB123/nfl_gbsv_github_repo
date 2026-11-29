"""Application Insights telemetry integration for dependency tracking and metrics.

Provides:
- Dependency tracking for outbound HTTP calls
- Custom metric logging for quota/usage headers
- Structured logging integration
"""

import contextlib
import logging
import os
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Azure Monitor environment variable that signals App Insights is available
APPINSIGHTS_CONNECTION_STRING_VAR = "APPLICATIONINSIGHTS_CONNECTION_STRING"
APPINSIGHTS_AUTH_STRING_VAR = "APPLICATIONINSIGHTS_AUTHENTICATION_STRING"
OTEL_LOGGER_NAME = "gbsv_nfl.otel"
OTEL_EXPORT_ALL_LOGS_VAR = "GBSV_NFL_OTEL_EXPORT_ALL_LOGS"
# Scoring ticks take 20-160 s; a train on the scoring timer took 35-44 min on
# 2026-11-02. Above this a model run is logged MODEL_RUN_SLOW (alerted in Bicep).
# model_refit: the weekly shadow refit job (3 h replica timeout); slow past 150 min.
MODEL_RUN_SLOW_SECONDS = {
    "model_pipeline_timer": 600.0,
    "model_train_timer": 3300.0,
    "model_refit": 9000.0,
}
_telemetry_configured = False
_duration_histogram: Any = None


def _aad_credential() -> Any:
    """Managed identity credential from ``ClientId=<id>;Authorization=AAD`` (or None)."""
    raw = os.environ.get(APPINSIGHTS_AUTH_STRING_VAR, "")
    parts = dict(
        item.split("=", 1) for item in raw.split(";") if "=" in item
    )
    if parts.get("Authorization", "").upper() != "AAD":
        return None
    from azure.identity import ManagedIdentityCredential

    client_id = parts.get("ClientId", "").strip()
    return ManagedIdentityCredential(client_id=client_id) if client_id else (
        ManagedIdentityCredential()
    )


def configure_telemetry() -> bool:
    """Configure Azure Monitor OpenTelemetry once per worker. Never raises.

    Returns True when the exporter was configured.
    """
    global _telemetry_configured
    if _telemetry_configured or not is_appinsights_enabled():
        return _telemetry_configured
    try:
        from azure.monitor.opentelemetry import configure_azure_monitor

        kwargs: dict[str, Any] = {
            "connection_string": os.environ[APPINSIGHTS_CONNECTION_STRING_VAR],
            "enable_live_metrics": False,
        }
        # Worker logs already reach App Insights through the Functions host. Outside
        # it (Container Apps Jobs) every log must be exported, or MODEL_RUN_* and
        # PIPELINE_*_FAILED traces would never reach the AppTraces alerts.
        if not export_all_logs():
            kwargs["logger_name"] = OTEL_LOGGER_NAME
        credential = _aad_credential()
        if credential is not None:
            kwargs["credential"] = credential
        configure_azure_monitor(**kwargs)
        _telemetry_configured = True
    except Exception as error:  # telemetry must never block startup
        logger.warning("Failed to configure Azure Monitor OpenTelemetry: %s", type(error).__name__)
    return _telemetry_configured


def export_all_logs() -> bool:
    """True outside the Functions host (``GBSV_NFL_OTEL_EXPORT_ALL_LOGS=true``)."""
    return os.environ.get(OTEL_EXPORT_ALL_LOGS_VAR, "").strip().lower() in {"1", "true", "yes"}


def flush_telemetry(timeout_ms: int = 30_000) -> None:
    """Flush OpenTelemetry providers before a short-lived process exits. Never raises."""
    if not _telemetry_configured:
        return
    try:
        from opentelemetry import metrics, trace
        from opentelemetry._logs import get_logger_provider

        for provider in (trace.get_tracer_provider(), metrics.get_meter_provider(),
                         get_logger_provider()):
            flush = getattr(provider, "force_flush", None)
            if callable(flush):
                with contextlib.suppress(Exception):
                    flush(timeout_ms)
    except Exception as error:
        logger.warning("Telemetry flush failed: %s", type(error).__name__)


def _histogram() -> Any:
    global _duration_histogram
    if _duration_histogram is None:
        try:
            from opentelemetry import metrics

            _duration_histogram = metrics.get_meter("gbsv_nfl.pipeline").create_histogram(
                "gbsv_nfl.model_run.duration",
                unit="s",
                description="Wall-clock duration of model timer runs",
            )
        except Exception:
            _duration_histogram = False
    return _duration_histogram or None


def record_model_run_duration(
    function_name: str,
    elapsed_s: float,
    *,
    status: str,
    windows: int | None = None,
) -> bool:
    """Emit run-duration telemetry for a model timer. Returns True when slow.

    Always writes one ``MODEL_RUN_DURATION`` trace (queryable as
    ``customDimensions.elapsed_s``) and, when OpenTelemetry is configured, records
    the ``gbsv_nfl.model_run.duration`` histogram. Runs over the function's budget
    also log ``MODEL_RUN_SLOW`` at WARNING for the scheduled-query alert.
    """
    threshold = MODEL_RUN_SLOW_SECONDS.get(function_name, 600.0)
    slow = elapsed_s >= threshold
    dims = {
        "function": function_name,
        "elapsed_s": round(elapsed_s, 1),
        "status": status,
        "windows": windows,
        "slow_threshold_s": threshold,
    }
    logger.info(
        "MODEL_RUN_DURATION: function=%s elapsed_s=%.1f status=%s windows=%s",
        function_name,
        elapsed_s,
        status,
        windows,
        extra={"custom_dimensions": dims},
    )
    if slow:
        logger.warning(
            "MODEL_RUN_SLOW: function=%s elapsed_s=%.1f threshold_s=%.0f",
            function_name,
            elapsed_s,
            threshold,
            extra={"custom_dimensions": dims},
        )
    histogram = _histogram()
    if histogram is not None:
        with contextlib.suppress(Exception):
            histogram.record(elapsed_s, {"function": function_name, "status": status})
    return slow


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
        if self._appinsights_available:
            # Spans for httpx come from azure-monitor-opentelemetry's httpx
            # instrumentation (configure_telemetry); this wrapper only logs.
            try:
                import opentelemetry  # noqa: F401
            except ImportError:
                logger.warning(
                    "App Insights enabled but opentelemetry not available; "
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
