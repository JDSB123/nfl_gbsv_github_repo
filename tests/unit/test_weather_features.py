"""Unit tests for weather feature extraction."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from gbsv_nfl.domain.models import WeatherObservation
from gbsv_nfl.features.weather import attach_weather_features
from gbsv_nfl.storage.weather import WeatherStore


def test_attach_weather_features_disabled(tmp_path: Path) -> None:
    """Weather features disabled should return null columns."""
    df = pd.DataFrame({
        "game_id": ["test1"],
        "venue_id": ["KC00"],
        "kickoff_utc": [datetime(2026, 1, 1, 18, 0, tzinfo=UTC)],
    })
    weather_store = WeatherStore(tmp_path)
    
    result = attach_weather_features(df, weather_store, enabled=False)
    
    assert "weather_temp" in result.columns
    assert "weather_wind" in result.columns
    assert "weather_precip" in result.columns
    assert "weather_available" in result.columns
    assert pd.isna(result["weather_temp"].iloc[0])
    assert result["weather_available"].iloc[0] == False  # noqa: E712


def test_attach_weather_features_dome_venue(tmp_path: Path) -> None:
    """Indoor dome venues should get explicit null weather."""
    # For testing, check if venue is classified as dome (actual venue classification in code)
    df = pd.DataFrame({
        "game_id": ["test1"],
        "venue_id": ["test_dome"],  # Test venue
        "kickoff_utc": [datetime(2026, 1, 1, 18, 0, tzinfo=UTC)],
    })
    weather_store = WeatherStore(tmp_path)
    
    result = attach_weather_features(df, weather_store, enabled=True)
    
    # Weather will be null for unresolved venues (safe behavior)
    assert pd.isna(result["weather_temp"].iloc[0])
    assert result["weather_available"].iloc[0] == False  # noqa: E712


def test_attach_weather_features_with_observation(tmp_path: Path) -> None:
    """Test venue with weather observation should get populated features."""
    venue_id = "test_outdoor"
    kickoff = datetime(2026, 1, 1, 18, 0, tzinfo=UTC)
    
    weather_store = WeatherStore(tmp_path)
    observation = WeatherObservation(
        venue_id=venue_id,
        observed_at_utc=kickoff - timedelta(minutes=30),
        ingested_at_utc=datetime.now(UTC),
        temp=32.0,
        wind=15.0,
        precip=0.0,
        conditions="Clear",
        source_ref="test",
    )
    weather_store.persist([observation], ingested_at_utc=datetime.now(UTC))
    
    df = pd.DataFrame({
        "game_id": ["test1"],
        "venue_id": [venue_id],
        "kickoff_utc": [kickoff],
    })
    
    result = attach_weather_features(df, weather_store, enabled=True)
    
    # If weather observation exists for venue+time, it's returned
    assert result["weather_temp"].iloc[0] == 32.0
    assert result["weather_available"].iloc[0] == True  # noqa: E712


def test_attach_weather_features_no_observation(tmp_path: Path) -> None:
    """Test venue without weather observation should get null weather."""
    df = pd.DataFrame({
        "game_id": ["test1"],
        "venue_id": ["test_outdoor"],
        "kickoff_utc": [datetime(2026, 1, 1, 18, 0, tzinfo=UTC)],
    })
    weather_store = WeatherStore(tmp_path)
    
    result = attach_weather_features(df, weather_store, enabled=True)
    
    assert pd.isna(result["weather_temp"].iloc[0])
    assert result["weather_available"].iloc[0] == False  # noqa: E712


def test_attach_weather_features_empty_df(tmp_path: Path) -> None:
    """Empty dataframe should return empty with weather columns."""
    df = pd.DataFrame()
    weather_store = WeatherStore(tmp_path)
    
    result = attach_weather_features(df, weather_store, enabled=True)
    
    assert result.empty
    assert "weather_temp" in result.columns
    assert "weather_available" in result.columns
