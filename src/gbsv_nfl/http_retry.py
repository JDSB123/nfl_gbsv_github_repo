"""Resilient HTTP client with bounded retry, exponential backoff, and jitter.

Addresses transient failures (429, 5xx, timeouts) with Retry-After support.
Idempotent requests (GET, HEAD, OPTIONS, TRACE) are retried automatically.
Non-idempotent requests (POST, PUT, PATCH, DELETE) are NOT retried by default
to prevent double-spending quota or duplicate operations.
"""

import contextlib
import logging
import random
import time
from collections.abc import Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY_SECONDS = 1.0
DEFAULT_MAX_DELAY_SECONDS = 32.0
DEFAULT_JITTER_FACTOR = 0.25

# HTTP methods considered safe to retry without risking duplicate operations
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})

# Status codes that warrant retry
RETRIABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class RetryTransport(httpx.BaseTransport):
    """HTTP transport that implements bounded retry with exponential backoff and jitter.

    Only retries idempotent methods by default. Respects Retry-After headers.
    """

    def __init__(
        self,
        wrapped: httpx.BaseTransport,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
        max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
        jitter_factor: float = DEFAULT_JITTER_FACTOR,
        retry_non_idempotent: bool = False,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if base_delay <= 0:
            raise ValueError("base_delay must be positive")
        if max_delay < base_delay:
            raise ValueError("max_delay must be >= base_delay")
        if not 0 <= jitter_factor <= 1:
            raise ValueError("jitter_factor must be in [0, 1]")

        self._wrapped = wrapped
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._jitter_factor = jitter_factor
        self._retry_non_idempotent = retry_non_idempotent

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self._wrapped.handle_request(request)
                if self._should_retry_response(response, attempt, request.method):
                    delay = self._compute_delay(response, attempt)
                    logger.warning(
                        "Retryable HTTP %d for %s %s; attempt %d/%d; delay=%.2fs",
                        response.status_code,
                        request.method,
                        request.url,
                        attempt + 1,
                        self._max_retries + 1,
                        delay,
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                return response
            except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as error:
                if self._should_retry_exception(error, attempt, request.method):
                    delay = self._compute_delay(None, attempt)
                    logger.warning(
                        "Retryable network error for %s %s: %s; attempt %d/%d; delay=%.2fs",
                        request.method,
                        request.url,
                        type(error).__name__,
                        attempt + 1,
                        self._max_retries + 1,
                        delay,
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                raise

    def _should_retry_response(
        self, response: httpx.Response, attempt: int, method: str
    ) -> bool:
        if attempt >= self._max_retries:
            return False
        if response.status_code not in RETRIABLE_STATUS_CODES:
            return False
        if method.upper() not in IDEMPOTENT_METHODS and not self._retry_non_idempotent:
            logger.info(
                "Non-idempotent %s not retried for HTTP %d",
                method,
                response.status_code,
            )
            return False
        return True

    def _should_retry_exception(
        self, error: Exception, attempt: int, method: str
    ) -> bool:
        if attempt >= self._max_retries:
            return False
        if method.upper() not in IDEMPOTENT_METHODS and not self._retry_non_idempotent:
            logger.info(
                "Non-idempotent %s not retried after %s",
                method,
                type(error).__name__,
            )
            return False
        return True

    def _compute_delay(self, response: httpx.Response | None, attempt: int) -> float:
        """Compute retry delay with exponential backoff, Retry-After, and jitter."""
        if response is not None and "retry-after" in response.headers:
            retry_after = response.headers["retry-after"]
            try:
                # Retry-After can be seconds (int) or HTTP date (RFC 7231)
                delay = float(retry_after)
                return min(delay, self._max_delay)
            except ValueError:
                pass  # Ignore malformed Retry-After; fall back to exponential

        delay = self._base_delay * (2**attempt)
        delay = min(delay, self._max_delay)
        jitter = delay * self._jitter_factor * (2 * random.random() - 1)
        return float(max(0, delay + jitter))

    def close(self) -> None:
        self._wrapped.close()


def create_resilient_client(
    *,
    timeout: float = 30.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
    jitter_factor: float = DEFAULT_JITTER_FACTOR,
    retry_non_idempotent: bool = False,
    **kwargs: Any,
) -> httpx.Client:
    """Create an httpx.Client with bounded retry transport and secret redaction.

    Args:
        timeout: Request timeout in seconds
        max_retries: Maximum number of retry attempts per request
        base_delay: Base delay for exponential backoff
        max_delay: Cap on retry delay
        jitter_factor: Jitter amplitude as a fraction of delay
        retry_non_idempotent: Whether to retry POST/PUT/PATCH/DELETE
        **kwargs: Additional httpx.Client arguments

    Returns:
        Configured httpx.Client with retry transport and redaction hooks
    """
    from gbsv_nfl.logging_redact import create_redacting_httpx_event_hooks
    
    base_transport = httpx.HTTPTransport()
    retry_transport = RetryTransport(
        base_transport,
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter_factor=jitter_factor,
        retry_non_idempotent=retry_non_idempotent,
    )
    
    # Merge redaction event hooks with any user-provided hooks
    event_hooks = kwargs.pop("event_hooks", {})
    redaction_hooks = create_redacting_httpx_event_hooks()
    for event, handlers in redaction_hooks.items():
        event_hooks.setdefault(event, []).extend(handlers)
    
    return httpx.Client(
        transport=retry_transport,
        timeout=timeout,
        event_hooks=event_hooks,
        **kwargs,
    )


def with_retry(
    func: Callable[..., httpx.Response],
    *args: Any,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
    jitter_factor: float = DEFAULT_JITTER_FACTOR,
    **kwargs: Any,
) -> httpx.Response:
    """Wrap a single httpx request function call with retry logic.

    Useful for wrapping client.get(), client.post(), etc. when you don't
    want to create a full resilient client.
    """
    attempt = 0
    while True:
        try:
            response = func(*args, **kwargs)
            if (
                response.status_code in RETRIABLE_STATUS_CODES
                and attempt < max_retries
            ):
                delay = base_delay * (2**attempt)
                delay = min(delay, max_delay)
                jitter = delay * jitter_factor * (2 * random.random() - 1)
                delay = max(0, delay + jitter)
                if "retry-after" in response.headers:
                    with contextlib.suppress(ValueError):
                        delay = min(float(response.headers["retry-after"]), max_delay)
                logger.warning(
                    "Retryable HTTP %d; attempt %d/%d; delay=%.2fs",
                    response.status_code,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                time.sleep(delay)
                attempt += 1
                continue
            return response
        except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as error:
            if attempt < max_retries:
                delay = base_delay * (2**attempt)
                delay = min(delay, max_delay)
                jitter = delay * jitter_factor * (2 * random.random() - 1)
                delay = max(0, delay + jitter)
                logger.warning(
                    "Retryable network error: %s; attempt %d/%d; delay=%.2fs",
                    type(error).__name__,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                time.sleep(delay)
                attempt += 1
                continue
            raise
