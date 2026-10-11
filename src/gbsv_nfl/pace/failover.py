"""PACE failover manager with automatic tier fallback."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from gbsv_nfl.pace.config import PACEDomainConfig, PACETier
from gbsv_nfl.pace.health import ProviderHealth
from gbsv_nfl.pace.provenance import ProviderResult, create_provenance

logger = logging.getLogger(__name__)

T = TypeVar("T")


class FailoverManager(Generic[T]):
    """Manages PACE failover for a single domain."""

    def __init__(
        self,
        domain_config: PACEDomainConfig,
        health_registry: dict[str, ProviderHealth],
    ) -> None:
        self.config = domain_config
        self.health = health_registry
        self._last_successful_tier: PACETier | None = None

    def execute_with_failover(
        self,
        provider_functions: dict[PACETier, Callable[[], T]],
        *,
        degradation_detector: Callable[[T, PACETier], list[str]] | None = None,
    ) -> ProviderResult[T] | None:
        """Execute provider call with automatic PACE failover.

        Args:
            provider_functions: Mapping from tier to callable that executes the provider call
            degradation_detector: Optional function that inspects result and returns
                degradation flags

        Returns:
            ProviderResult with data and provenance, or None if all tiers failed
        """
        errors: list[tuple[PACETier, Exception]] = []

        for tier in self.config.active_tiers():
            provider = self.config.get_provider(tier)
            if not provider:
                continue

            # Check circuit breaker
            health = self.health.get(provider.name)
            if health and health.is_circuit_open():
                logger.info(
                    "Skipping %s (%s) - circuit breaker open",
                    provider.name,
                    tier,
                )
                continue

            # Try this tier
            if tier not in provider_functions:
                logger.warning(
                    "No provider function defined for tier %s in domain %s",
                    tier,
                    self.config.domain,
                )
                continue

            try:
                logger.info(
                    "Attempting %s provider: %s (%s)",
                    self.config.domain,
                    provider.name,
                    tier,
                )
                data = provider_functions[tier]()

                # Detect degradation flags
                flags = []
                if tier != PACETier.PRIMARY:
                    flags.append(f"{self.config.domain}_using_{tier}")
                if degradation_detector:
                    flags.extend(degradation_detector(data, tier))

                provenance = create_provenance(
                    domain=self.config.domain,
                    tier=tier,
                    provider_name=provider.name,
                    degradation_flags=flags,
                )

                self._last_successful_tier = tier

                if tier != PACETier.PRIMARY:
                    logger.warning(
                        "%s using %s tier (provider: %s, flags: %s)",
                        self.config.domain,
                        tier,
                        provider.name,
                        flags,
                    )

                return ProviderResult(data=data, provenance=provenance)

            except Exception as e:
                errors.append((tier, e))
                logger.error(
                    "Provider %s (%s) failed: %s",
                    provider.name,
                    tier,
                    e,
                    exc_info=True,
                )
                # Continue to next tier

        # All tiers failed
        logger.error(
            "All PACE tiers failed for domain %s. Errors: %s",
            self.config.domain,
            errors,
        )
        return None

    def last_successful_tier(self) -> PACETier | None:
        """Return the last tier that succeeded, for monitoring."""
        return self._last_successful_tier


def create_degradation_flags_detector(
    *,
    min_book_count: int | None = None,
    max_age_hours: float | None = None,
) -> Callable[[Any, PACETier], list[str]]:
    """Create a degradation detector for common patterns.

    Args:
        min_book_count: Flag if fewer than N books in odds data
        max_age_hours: Flag if data is older than N hours

    Returns:
        Function that inspects result and returns degradation flags
    """

    def detect(data: Any, tier: PACETier) -> list[str]:
        flags = []

        # Check book count for odds data
        if (
            min_book_count is not None
            and hasattr(data, "book_count")
            and data.book_count < min_book_count
        ):
            flags.append(f"book_count_low_{data.book_count}")

        # Check age for any timestamped data
        if max_age_hours is not None and hasattr(data, "timestamp"):
            from datetime import UTC, datetime

            age_hours = (datetime.now(UTC) - data.timestamp).total_seconds() / 3600
            if age_hours > max_age_hours:
                flags.append(f"data_age_{age_hours:.1f}h")

        return flags

    return detect
