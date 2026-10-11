"""Provenance tagging for PACE provider results."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Generic, TypeVar

from gbsv_nfl.pace.config import PACEDomain, PACETier

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Provenance:
    """Provenance metadata for a data retrieval."""

    domain: PACEDomain
    source_tier: PACETier
    provider_name: str
    retrieved_at_utc: datetime
    health_status: str  # "healthy", "degraded", "failed"
    degradation_flags: tuple[str, ...] = ()
    latency_ms: float | None = None

    def is_degraded(self) -> bool:
        """Return True if this result came from non-primary tier or has degradation flags."""
        return self.source_tier != PACETier.PRIMARY or len(self.degradation_flags) > 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "domain": self.domain,
            "source_tier": self.source_tier,
            "provider": self.provider_name,
            "retrieved_at_utc": self.retrieved_at_utc.isoformat(),
            "health_status": self.health_status,
            "degradation_flags": list(self.degradation_flags),
            "latency_ms": self.latency_ms,
        }


@dataclass(frozen=True, slots=True)
class ProviderResult(Generic[T]):
    """Result from a provider call with provenance."""

    data: T
    provenance: Provenance

    def map_data(self, transform: Any) -> ProviderResult[Any]:
        """Transform the data while preserving provenance."""
        return ProviderResult(data=transform(self.data), provenance=self.provenance)


@dataclass
class DegradationSummary:
    """Aggregated degradation status across all domains."""

    odds_tier: PACETier | None = None
    weather_tier: PACETier | None = None
    schedule_tier: PACETier | None = None
    injury_tier: PACETier | None = None
    clv_benchmark_tier: PACETier | None = None

    flags: list[str] = field(default_factory=list)

    def is_degraded(self) -> bool:
        """Return True if any domain is not using primary tier."""
        return any(
            [
                self.odds_tier and self.odds_tier != PACETier.PRIMARY,
                self.weather_tier and self.weather_tier != PACETier.PRIMARY,
                self.schedule_tier and self.schedule_tier != PACETier.PRIMARY,
                self.injury_tier and self.injury_tier != PACETier.PRIMARY,
                self.clv_benchmark_tier and self.clv_benchmark_tier != PACETier.PRIMARY,
                len(self.flags) > 0,
            ]
        )

    def serving_status(self) -> str:
        """Return serving status string for board."""
        if not self.is_degraded():
            return "READY"
        if any([self.odds_tier == PACETier.EMERGENCY, self.weather_tier == PACETier.EMERGENCY]):
            return "DEGRADED_EMERGENCY_FALLBACK"
        if any(
            [
                self.odds_tier == PACETier.CONTINGENCY,
                self.weather_tier == PACETier.CONTINGENCY,
            ]
        ):
            return "DEGRADED_CONTINGENCY_SOURCES"
        return "DEGRADED_ALTERNATE_SOURCES"

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        result: dict[str, Any] = {}
        if self.odds_tier:
            result["odds_tier"] = self.odds_tier
        if self.weather_tier:
            result["weather_tier"] = self.weather_tier
        if self.schedule_tier:
            result["schedule_tier"] = self.schedule_tier
        if self.injury_tier:
            result["injury_tier"] = self.injury_tier
        if self.clv_benchmark_tier:
            result["clv_benchmark_tier"] = self.clv_benchmark_tier
        if self.flags:
            result["flags"] = self.flags
        return result


def create_provenance(
    domain: PACEDomain,
    tier: PACETier,
    provider_name: str,
    *,
    degradation_flags: list[str] | None = None,
    latency_ms: float | None = None,
) -> Provenance:
    """Create provenance metadata for a successful provider call."""
    health_status = "healthy" if tier == PACETier.PRIMARY and not degradation_flags else "degraded"

    return Provenance(
        domain=domain,
        source_tier=tier,
        provider_name=provider_name,
        retrieved_at_utc=datetime.now(UTC),
        health_status=health_status,
        degradation_flags=tuple(degradation_flags or []),
        latency_ms=latency_ms,
    )
