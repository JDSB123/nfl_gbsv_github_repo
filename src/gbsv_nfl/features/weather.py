"""Weather feature extraction from point-in-time observations."""

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from gbsv_nfl.canonical.venues import resolve_venue
from gbsv_nfl.storage.weather import WeatherStore


def attach_weather_features(
    df: pd.DataFrame,
    weather_store: WeatherStore,
    *,
    enabled: bool = True,
) -> pd.DataFrame:
    """Attach point-in-time weather features for outdoor/retractable venues.
    
    Returns a copy of df with additional weather columns. Indoor dome games
    receive null weather values (explicit lack of weather relevance).
    
    Weather features are behind a feature flag (enabled parameter) since
    entitlement and coverage may vary by environment.
    """
    if not enabled or df.empty:
        return _attach_null_weather_columns(df)
    
    rows_with_weather: list[dict[str, Any]] = []
    
    for _, row in df.iterrows():
        venue_id = row.get("venue_id")
        kickoff_utc = row.get("kickoff_utc")
        
        if pd.isna(venue_id) or pd.isna(kickoff_utc):
            rows_with_weather.append(_null_weather_row())
            continue
        
        venue = resolve_venue(str(venue_id))
        
        # Indoor domes get explicit null weather (not missing, but not applicable)
        # Check roof attribute (venues may not have roof info)
        venue_roof = getattr(venue, "roof", None)
        if venue_roof and str(venue_roof) == "dome":
            rows_with_weather.append(_null_weather_row())
            continue
        
        # Retractable and outdoor venues get actual weather if available
        if not isinstance(kickoff_utc, datetime):
            try:
                kickoff_utc = pd.to_datetime(kickoff_utc, utc=True)
            except Exception:
                rows_with_weather.append(_null_weather_row())
                continue
        
        # Look for weather within ±1 hour of kickoff
        observations = weather_store.get_for_venue_time_window(
            str(venue_id),
            kickoff_utc - timedelta(hours=1),
            kickoff_utc + timedelta(hours=1),
        )
        
        if not observations:
            rows_with_weather.append(_null_weather_row())
            continue
        
        # Use the observation closest to kickoff
        closest = min(observations, key=lambda obs: abs(obs.observed_at_utc - kickoff_utc))
        
        rows_with_weather.append({
            "weather_temp": closest.temp,
            "weather_wind": closest.wind,
            "weather_precip": closest.precip,
            "weather_available": True,
            "weather_source": "visual_crossing",
        })
    
    weather_df = pd.DataFrame(rows_with_weather)
    return pd.concat([df.reset_index(drop=True), weather_df], axis=1)


def _null_weather_row() -> dict[str, Any]:
    """Null weather row for dome/unavailable cases."""
    return {
        "weather_temp": None,
        "weather_wind": None,
        "weather_precip": None,
        "weather_available": False,
        "weather_source": None,
    }


def _attach_null_weather_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach null weather columns when weather is disabled."""
    result = df.copy()
    result["weather_temp"] = None
    result["weather_wind"] = None
    result["weather_precip"] = None
    result["weather_available"] = False
    result["weather_source"] = None
    return result
