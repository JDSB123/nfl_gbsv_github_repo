"""Tests for feature registry."""

from typing import Any
from unittest.mock import Mock

from gbsv_nfl.features.registry import (
    FeatureGroup,
    MarketSignalsFeatureGroup,
    get_enabled_feature_groups,
    register_feature_group,
)
from gbsv_nfl.settings import Settings


def test_market_signals_feature_group_enabled() -> None:
    """Test MarketSignalsFeatureGroup is enabled when flag is True."""
    settings = Mock(spec=Settings)
    settings.market_signals_enabled = True
    
    group = MarketSignalsFeatureGroup()
    assert group.name == "market_signals"
    assert group.is_enabled(settings) is True


def test_market_signals_feature_group_disabled() -> None:
    """Test MarketSignalsFeatureGroup is disabled when flag is False."""
    settings = Mock(spec=Settings)
    settings.market_signals_enabled = False
    
    group = MarketSignalsFeatureGroup()
    assert group.is_enabled(settings) is False


def test_get_enabled_feature_groups_none_enabled() -> None:
    """Test get_enabled_feature_groups returns empty when all flags off."""
    settings = Mock(spec=Settings)
    settings.market_signals_enabled = False
    
    groups = get_enabled_feature_groups(settings)
    assert groups == []


def test_get_enabled_feature_groups_market_signals_enabled() -> None:
    """Test get_enabled_feature_groups includes market_signals when flag on."""
    settings = Mock(spec=Settings)
    settings.market_signals_enabled = True
    
    groups = get_enabled_feature_groups(settings)
    assert len(groups) == 1
    assert isinstance(groups[0], MarketSignalsFeatureGroup)


def test_register_feature_group() -> None:
    """Test register_feature_group adds custom feature group."""
    settings = Mock(spec=Settings)
    settings.market_signals_enabled = False
    
    # Create a custom feature group
    class CustomFeatureGroup(FeatureGroup):
        @property
        def name(self) -> str:
            return "custom"
        
        def is_enabled(self, settings: Settings) -> bool:
            # Mock settings can have any attribute in tests
            return bool(getattr(settings, "custom_feature_enabled", False))
        
        def extract_features(self, *args: Any, **kwargs: Any) -> None:
            return None
    
    custom_group = CustomFeatureGroup()
    # Add the custom attribute to the mock
    settings.custom_feature_enabled = True
    register_feature_group(custom_group)
    
    groups = get_enabled_feature_groups(settings)
    assert any(g.name == "custom" for g in groups)
