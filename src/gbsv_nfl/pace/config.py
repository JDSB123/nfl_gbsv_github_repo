"""PACE configuration and domain definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum


class PACETier(StrEnum):
    """Provider tier in the PACE hierarchy."""

    PRIMARY = "primary"
    ALTERNATE = "alternate"
    CONTINGENCY = "contingency"
    EMERGENCY = "emergency"


class PACEDomain(StrEnum):
    """Data domain with PACE failover support."""

    ODDS = "odds"
    SCHEDULE = "schedule"
    INJURIES = "injuries"
    WEATHER = "weather"
    CLV_BENCHMARK = "clv_benchmark"


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Configuration for one provider in a PACE chain."""

    name: str
    tier: PACETier
    enabled: bool
    health_check_url: str | None
    cost_tier: str  # "free", "low", "high"
    coverage: str
    notes: str = ""


@dataclass(frozen=True, slots=True)
class PACEDomainConfig:
    """PACE configuration for one data domain."""

    domain: PACEDomain
    providers: tuple[ProviderConfig, ...]

    def get_provider(self, tier: PACETier) -> ProviderConfig | None:
        """Return the provider at the specified tier, if enabled."""
        for provider in self.providers:
            if provider.tier == tier and provider.enabled:
                return provider
        return None

    def active_tiers(self) -> tuple[PACETier, ...]:
        """Return enabled tiers in order."""
        return tuple(p.tier for p in self.providers if p.enabled)


class PACEConfig:
    """Global PACE configuration loaded from environment."""

    def __init__(self) -> None:
        # Odds
        self.odds_primary_key = os.getenv("THE_ODDS_API_KEY")
        self.odds_alternate_key = os.getenv("THE_ODDS_API_KEY_2")
        self.betsapi_enabled = os.getenv("PACE_BETSAPI_ENABLED", "false").lower() == "true"

        # Weather
        self.visual_crossing_key = os.getenv("VIRTUAL_CROSSING_API_KEY")
        self.noaa_enabled = os.getenv("PACE_NOAA_ENABLED", "true").lower() == "true"
        self.open_meteo_enabled = os.getenv("PACE_OPEN_METEO_ENABLED", "true").lower() == "true"

        # Health check settings
        self.health_check_interval_seconds = int(
            os.getenv("PACE_HEALTH_CHECK_INTERVAL_SECONDS", "300")
        )
        self.circuit_breaker_threshold = float(
            os.getenv("PACE_CIRCUIT_BREAKER_THRESHOLD", "0.5")
        )
        self.circuit_breaker_window_seconds = int(
            os.getenv("PACE_CIRCUIT_BREAKER_WINDOW_SECONDS", "600")
        )

    def odds_domain(self) -> PACEDomainConfig:
        """Build PACE config for odds domain."""
        providers = []

        if self.odds_primary_key:
            providers.append(
                ProviderConfig(
                    name="the_odds_api_primary",
                    tier=PACETier.PRIMARY,
                    enabled=True,
                    health_check_url="https://api.the-odds-api.com/v4/sports/americanfootball_nfl",
                    cost_tier="high",
                    coverage="11 US books + Pinnacle",
                )
            )

        if self.odds_alternate_key:
            providers.append(
                ProviderConfig(
                    name="the_odds_api_alternate",
                    tier=PACETier.ALTERNATE,
                    enabled=True,
                    health_check_url="https://api.the-odds-api.com/v4/sports/americanfootball_nfl",
                    cost_tier="high",
                    coverage="11 US books + Pinnacle",
                )
            )

        if self.betsapi_enabled:
            providers.append(
                ProviderConfig(
                    name="betsapi",
                    tier=PACETier.CONTINGENCY,
                    enabled=True,
                    health_check_url="https://api.b365api.com/v3/events/upcoming",
                    cost_tier="low",
                    coverage="TBD (subscription lapsed)",
                    notes="Stub behind feature flag",
                )
            )

        providers.append(
            ProviderConfig(
                name="refuse_stale",
                tier=PACETier.EMERGENCY,
                enabled=True,
                health_check_url=None,
                cost_tier="free",
                coverage="Block serving if > 8h stale",
            )
        )

        return PACEDomainConfig(domain=PACEDomain.ODDS, providers=tuple(providers))

    def weather_domain(self) -> PACEDomainConfig:
        """Build PACE config for weather domain."""
        providers = []

        if self.visual_crossing_key:
            providers.append(
                ProviderConfig(
                    name="visual_crossing",
                    tier=PACETier.PRIMARY,
                    enabled=True,
                    health_check_url="https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/0,0/2026-01-01",
                    cost_tier="high",
                    coverage="Global including international venues",
                )
            )

        if self.noaa_enabled:
            providers.append(
                ProviderConfig(
                    name="noaa_nws",
                    tier=PACETier.ALTERNATE,
                    enabled=True,
                    health_check_url="https://api.weather.gov/points/39.7589,-84.1916",
                    cost_tier="free",
                    coverage="US venues only",
                )
            )

        if self.open_meteo_enabled:
            providers.append(
                ProviderConfig(
                    name="open_meteo",
                    tier=PACETier.CONTINGENCY,
                    enabled=True,
                    health_check_url="https://api.open-meteo.com/v1/forecast?latitude=0&longitude=0",
                    cost_tier="free",
                    coverage="Global, 10k requests/day",
                )
            )

        providers.append(
            ProviderConfig(
                name="neutral_weather",
                tier=PACETier.EMERGENCY,
                enabled=True,
                health_check_url=None,
                cost_tier="free",
                coverage="Historical venue averages with confidence penalty",
            )
        )

        return PACEDomainConfig(domain=PACEDomain.WEATHER, providers=tuple(providers))

    def clv_benchmark_domain(self) -> PACEDomainConfig:
        """Build PACE config for CLV benchmark domain."""
        return PACEDomainConfig(
            domain=PACEDomain.CLV_BENCHMARK,
            providers=(
                ProviderConfig(
                    name="pinnacle_close",
                    tier=PACETier.PRIMARY,
                    enabled=True,
                    health_check_url=None,
                    cost_tier="free",
                    coverage="Pinnacle closing line when available",
                    notes="Derived from captured odds, not separate endpoint",
                ),
                ProviderConfig(
                    name="consensus_close",
                    tier=PACETier.ALTERNATE,
                    enabled=True,
                    health_check_url=None,
                    cost_tier="free",
                    coverage="≥6 book median no-vig close",
                ),
                ProviderConfig(
                    name="nflverse_close",
                    tier=PACETier.CONTINGENCY,
                    enabled=True,
                    health_check_url=None,
                    cost_tier="free",
                    coverage="Historical nflverse schedule closes only",
                ),
                ProviderConfig(
                    name="verified_historical",
                    tier=PACETier.EMERGENCY,
                    enabled=True,
                    health_check_url=None,
                    cost_tier="free",
                    coverage="Prior season verified captures (same season only)",
                ),
            ),
        )
