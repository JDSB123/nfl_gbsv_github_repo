"""Provider health checking and circuit breaker logic."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

import httpx

from gbsv_nfl.logging_redact import safe_error_text

logger = logging.getLogger(__name__)


class HealthStatus(StrEnum):
    """Provider health status."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass
class HealthCheckResult:
    """Result of a single health check."""

    success: bool
    latency_ms: float
    timestamp: datetime
    error: str | None = None
    status_code: int | None = None


@dataclass
class ProviderHealth:
    """Rolling health metrics for one provider."""

    provider_name: str
    window_seconds: int = 600  # 10 minutes
    threshold: float = 0.5  # 50% success rate

    _checks: deque[HealthCheckResult] = field(default_factory=deque)
    _circuit_open: bool = False
    _circuit_opened_at: datetime | None = None

    def record_check(self, result: HealthCheckResult) -> None:
        """Record a health check result and prune old entries."""
        self._checks.append(result)
        cutoff = datetime.now(UTC) - timedelta(seconds=self.window_seconds)
        while self._checks and self._checks[0].timestamp < cutoff:
            self._checks.popleft()

        # Update circuit breaker state
        success_rate = self.success_rate()
        if success_rate is not None and success_rate < self.threshold:
            if not self._circuit_open:
                self._circuit_open = True
                self._circuit_opened_at = datetime.now(UTC)
                logger.warning(
                    "Circuit breaker opened for %s (success rate: %.2f%%)",
                    self.provider_name,
                    success_rate * 100,
                )
        elif (
            success_rate is not None
            and success_rate >= self.threshold + 0.1
            and self._circuit_open
        ):
            # Hysteresis: require 60% success to close after opening at 50% failure
            self._circuit_open = False
            self._circuit_opened_at = None
            logger.info(
                "Circuit breaker closed for %s (success rate: %.2f%%)",
                self.provider_name,
                success_rate * 100,
            )

    def success_rate(self) -> float | None:
        """Return success rate over the window, or None if insufficient data."""
        if not self._checks:
            return None
        total = len(self._checks)
        successes = sum(1 for check in self._checks if check.success)
        return successes / total

    def is_circuit_open(self) -> bool:
        """Return True if circuit breaker is open (provider should not be used)."""
        return self._circuit_open

    def health_score(self) -> float:
        """Return health score 0.0-1.0, or 0.0 if circuit is open."""
        if self._circuit_open:
            return 0.0
        rate = self.success_rate()
        return rate if rate is not None else 1.0

    def status(self) -> HealthStatus:
        """Return current health status."""
        if self._circuit_open:
            return HealthStatus.FAILED
        rate = self.success_rate()
        if rate is None:
            return HealthStatus.UNKNOWN
        if rate >= 0.9:
            return HealthStatus.HEALTHY
        if rate >= self.threshold:
            return HealthStatus.DEGRADED
        return HealthStatus.FAILED

    def latency_p95(self) -> float | None:
        """Return 95th percentile latency in ms, or None if insufficient data."""
        if len(self._checks) < 5:
            return None
        latencies = sorted(check.latency_ms for check in self._checks if check.success)
        if not latencies:
            return None
        idx = int(len(latencies) * 0.95)
        return latencies[min(idx, len(latencies) - 1)]

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "provider": self.provider_name,
            "status": self.status(),
            "health_score": self.health_score(),
            "success_rate": self.success_rate(),
            "latency_p95_ms": self.latency_p95(),
            "circuit_open": self._circuit_open,
            "recent_checks": len(self._checks),
        }


def check_http_endpoint(
    url: str, *, timeout_seconds: float = 10.0, api_key: str | None = None
) -> HealthCheckResult:
    """Perform HTTP health check on an endpoint."""
    start = time.perf_counter()
    timestamp = datetime.now(UTC)

    try:
        headers = {}
        if api_key:
            headers["x-api-key"] = api_key

        with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
            response = client.get(url, headers=headers)
            latency_ms = (time.perf_counter() - start) * 1000.0

            if response.status_code == 200:
                return HealthCheckResult(
                    success=True,
                    latency_ms=latency_ms,
                    timestamp=timestamp,
                    status_code=response.status_code,
                )
            else:
                return HealthCheckResult(
                    success=False,
                    latency_ms=latency_ms,
                    timestamp=timestamp,
                    status_code=response.status_code,
                    error=f"HTTP {response.status_code}",
                )

    except Exception as e:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return HealthCheckResult(
            success=False,
            latency_ms=latency_ms,
            timestamp=timestamp,
            error=safe_error_text(e),
        )
