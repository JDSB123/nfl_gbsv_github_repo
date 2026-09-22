"""Leakage-safe travel, roof, and prior-week injury features."""

from __future__ import annotations

from datetime import UTC, datetime
from math import asin, cos, radians, sin, sqrt
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.providers.nflverse_injuries import InjuryReportRow, prior_week_out_counts

SITUATION_FEATURE_COLS = (
    "outdoor",
    "is_neutral_site",
)
SITUATION_SPARSE_COLS = (
    "temp",
    "wind",
    "away_travel_miles",
    "home_travel_miles",
    "away_tz_shift_hours",
    "home_skill_out_prior",
    "away_skill_out_prior",
    "home_qb_out_prior",
    "away_qb_out_prior",
)
_EARTH_MILES = 3958.8
_OUTDOOR_ROOFS = {"outdoors", "open"}


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlmb = radians(lon2 - lon1)
    chord = sin(dphi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(dlmb / 2) ** 2
    return 2 * _EARTH_MILES * asin(min(1.0, sqrt(chord)))


def attach_situation(
    frame: pd.DataFrame, injury_rows: tuple[InjuryReportRow, ...] = ()
) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    if "roof" in out.columns:
        out["outdoor"] = out["roof"].map(_outdoor_flag)
    if "is_neutral_site" in out.columns:
        out["is_neutral_site"] = out["is_neutral_site"].map(
            lambda value: int(bool(value)) if pd.notna(value) else None
        )
    out = _attach_travel(out)
    if injury_rows:
        out = _attach_injuries(out, injury_rows)
    return out


def _outdoor_flag(roof: object) -> int | None:
    if roof is None or (isinstance(roof, float) and pd.isna(roof)):
        return None
    text = str(roof).lower()
    if text in _OUTDOOR_ROOFS:
        return 1
    if text in {"dome", "closed", "retractable"}:
        return 0
    return None


def _attach_travel(frame: pd.DataFrame) -> pd.DataFrame:
    needed = {
        "home_team_id",
        "away_team_id",
        "season",
        "week",
        "latitude",
        "longitude",
        "timezone",
    }
    if not needed.issubset(frame.columns):
        return frame
    out = frame.copy()
    previous: dict[str, dict[str, object]] = {}
    away_miles: list[float | None] = []
    home_miles: list[float | None] = []
    tz_shift: list[float | None] = []
    sort_columns = ["season", "week", "game_id"]
    if "kickoff_utc" in out.columns:
        sort_columns = ["kickoff_utc", "game_id"]
    ordered = list(out.sort_values(sort_columns).index)
    by_index: dict[object, tuple[float | None, float | None, float | None]] = {}
    for idx in ordered:
        row = out.loc[idx]
        lat = row.get("latitude")
        lon = row.get("longitude")
        tz = row.get("timezone")
        home_id = str(row["home_team_id"])
        away_id = str(row["away_team_id"])
        by_index[idx] = (
            _travel_from(previous.get(away_id), lat, lon),
            _travel_from(previous.get(home_id), lat, lon),
            _tz_shift(previous.get(away_id), tz, row.get("kickoff_utc")),
        )
        here = {"lat": lat, "lon": lon, "tz": tz}
        previous[home_id] = here
        previous[away_id] = here
    for idx in out.index:
        miles_away, miles_home, shift = by_index[idx]
        away_miles.append(miles_away)
        home_miles.append(miles_home)
        tz_shift.append(shift)
    out["away_travel_miles"] = away_miles
    out["home_travel_miles"] = home_miles
    out["away_tz_shift_hours"] = tz_shift
    return out


def _travel_from(
    prior: dict[str, object] | None, lat: object, lon: object
) -> float | None:
    if prior is None or pd.isna(lat) or pd.isna(lon):
        return None
    prior_lat, prior_lon = prior.get("lat"), prior.get("lon")
    if pd.isna(prior_lat) or pd.isna(prior_lon):
        return None
    try:
        origin_lat = float(str(prior_lat))
        origin_lon = float(str(prior_lon))
        dest_lat = float(str(lat))
        dest_lon = float(str(lon))
    except (TypeError, ValueError):
        return None
    return round(haversine_miles(origin_lat, origin_lon, dest_lat, dest_lon), 1)


def _tz_shift(
    prior: dict[str, object] | None,
    dest_tz: object,
    kickoff_utc: object,
) -> float | None:
    if prior is None or not dest_tz or pd.isna(dest_tz) or not kickoff_utc:
        return None
    origin = prior.get("tz")
    if not origin or pd.isna(origin):
        return None
    try:
        kickoff = datetime.fromisoformat(str(kickoff_utc).replace("Z", "+00:00"))
        if kickoff.utcoffset() is None:
            return None
        instant = kickoff.astimezone(UTC)
        origin_offset = instant.astimezone(ZoneInfo(str(origin))).utcoffset()
        destination_offset = instant.astimezone(ZoneInfo(str(dest_tz))).utcoffset()
    except (ValueError, ZoneInfoNotFoundError):
        return None
    if origin_offset is None or destination_offset is None:
        return None
    return (destination_offset - origin_offset).total_seconds() / 3600.0


def _attach_injuries(frame: pd.DataFrame, rows: tuple[InjuryReportRow, ...]) -> pd.DataFrame:
    needed = {"home_team_id", "away_team_id", "season", "week"}
    if not needed.issubset(frame.columns):
        return frame
    out = frame.copy()
    home_skill: list[int | None] = []
    away_skill: list[int | None] = []
    home_qb: list[int | None] = []
    away_qb: list[int | None] = []
    for _, row in out.iterrows():
        h_skill, h_qb = prior_week_out_counts(
            rows, team_id=str(row["home_team_id"]), season=int(row["season"]), week=int(row["week"])
        )
        a_skill, a_qb = prior_week_out_counts(
            rows, team_id=str(row["away_team_id"]), season=int(row["season"]), week=int(row["week"])
        )
        home_skill.append(h_skill)
        away_skill.append(a_skill)
        home_qb.append(h_qb)
        away_qb.append(a_qb)
    out["home_skill_out_prior"] = home_skill
    out["away_skill_out_prior"] = away_skill
    out["home_qb_out_prior"] = home_qb
    out["away_qb_out_prior"] = away_qb
    return out
