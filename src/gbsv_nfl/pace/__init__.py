"""PACE (Primary/Alternate/Contingency/Emergency) data source management.

Provides automatic failover, health checks, and degraded status tracking for all
external data providers.
"""

from gbsv_nfl.pace.config import PACEConfig, PACEDomain, PACETier
from gbsv_nfl.pace.health import HealthStatus, ProviderHealth
from gbsv_nfl.pace.provenance import Provenance, ProviderResult

__all__ = [
    "HealthStatus",
    "PACEConfig",
    "PACEDomain",
    "PACETier",
    "Provenance",
    "ProviderHealth",
    "ProviderResult",
]
