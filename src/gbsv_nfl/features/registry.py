"""Optional feature group registry for flag-gated dataset enrichment.

Provides a central registry pattern for feature modules that can be conditionally
enabled via settings flags. This avoids merge conflicts when multiple PRs add
optional feature groups (e.g. market signals, nflverse/ESPN features).

Usage in dataset build/baseline:
    from gbsv_nfl.features.registry import get_enabled_feature_groups
    from gbsv_nfl.settings import get_settings
    
    settings = get_settings()
    feature_groups = get_enabled_feature_groups(settings)
    for group in feature_groups:
        group.extract_and_merge(dataset, observations, ...)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gbsv_nfl.settings import Settings


class FeatureGroup(ABC):
    """Abstract base for optional feature groups."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Feature group identifier for logging/telemetry."""
        ...
    
    @abstractmethod
    def is_enabled(self, settings: Settings) -> bool:
        """Check if this feature group is enabled via settings flags."""
        ...
    
    @abstractmethod
    def extract_features(self, *args: Any, **kwargs: Any) -> Any:
        """Extract features for this group. Signature varies by feature type."""
        ...


class MarketSignalsFeatureGroup(FeatureGroup):
    """Market signal features from stored Odds API snapshots (off by default)."""
    
    @property
    def name(self) -> str:
        return "market_signals"
    
    def is_enabled(self, settings: Settings) -> bool:
        return settings.market_signals_enabled
    
    def extract_features(self, *args: Any, **kwargs: Any) -> Any:
        """Extract market signals. See market_signals.py for actual implementation."""
        from gbsv_nfl.features.market_signals import extract_market_signals
        return extract_market_signals(*args, **kwargs)


# Registry of all optional feature groups
_FEATURE_GROUPS: list[FeatureGroup] = [
    MarketSignalsFeatureGroup(),
    # PR 508 will add: NflverseEspnFeatureGroup() here
]


def get_enabled_feature_groups(settings: Settings) -> list[FeatureGroup]:
    """Return list of feature groups enabled by current settings flags.
    
    Args:
        settings: Application settings with feature flags
        
    Returns:
        List of enabled FeatureGroup instances, in registration order
    """
    return [group for group in _FEATURE_GROUPS if group.is_enabled(settings)]


def register_feature_group(group: FeatureGroup) -> None:
    """Register an additional feature group (for testing or extensions).
    
    Args:
        group: FeatureGroup instance to register
    """
    if group not in _FEATURE_GROUPS:
        _FEATURE_GROUPS.append(group)
