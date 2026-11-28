"""Situational Elo (elo_v2): MOV-adjusted, offseason regression, QB change, rest and travel.

Pregame home edge in Elo points::

    hfa (0 at neutral sites)
    - qb * home_qb_change + qb * away_qb_change
    + rest * clip(home_rest - away_rest, -7, 7)
    + travel * (away_miles - home_miles) / 1000
    + tz * (|away_tz_shift| - |home_tz_shift|)

Travel and time-zone shift are measured from each team's home stadium (its most
recent non-neutral home venue in the history) to the game venue. Ratings are
updated with the 538 margin-of-victory multiplier and regress toward the mean
between seasons. 25 Elo points = 1 point of spread.

Parameters were tuned on 2005-2022 pregame predictions only (walk-forward with the
same 3-season window production uses), evaluated once on 2023-2025, and 2026 is
held out. See docs/audits/elo_v2_tuning.md. Market lines are never inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from gbsv_nfl.canonical.venues import resolve_venue
from gbsv_nfl.features.situation import haversine_miles

ELO_MEAN = 1505.0
ELO_PER_POINT = 25.0
REST_CLIP_DAYS = 7
_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
# venues_data.json carries a few non-IANA zone names.
_TZ_ALIASES = {"Europe/Frankfurt": "Europe/Berlin", "Europe/Munich": "Europe/Berlin"}


@dataclass(frozen=True, slots=True)
class EloParams:
    k: float = 20.0
    hfa: float = 35.0
    revert: float = 0.5
    qb: float = 60.0
    rest: float = 0.0  # Elo per day of rest advantage (clipped to +/-7 days)
    travel: float = 0.0  # Elo per 1000 miles of extra travel by the opponent
    tz: float = 0.0  # Elo per hour of extra time-zone shift by the opponent


# Tuned on 2005-2022 only (docs/audits/elo_v2_tuning.md).
ELO_V2 = EloParams(k=20.0, hfa=45.0, revert=0.4, qb=75.0, rest=4.0, travel=2.0, tz=0.0)
# The v1 production Elo (constant HFA, no rest/travel), kept for comparison.
ELO_V1 = EloParams(k=20.0, hfa=35.0, revert=0.5, qb=60.0)


@dataclass(frozen=True, slots=True)
class EloProjection:
    home_elo: float
    away_elo: float
    adjustment: float  # pregame home edge in Elo points (hfa + qb + rest + travel + tz)
    home_spread_points: float  # projected home margin (positive = home favored)
    home_win_prob: float
    parts: Mapping[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "home_elo": round(self.home_elo, 1),
            "away_elo": round(self.away_elo, 1),
            "home_margin": round(self.home_spread_points, 2),
            "home_spread": round(-self.home_spread_points, 2),
            "home_win_prob": round(self.home_win_prob, 4),
            "adjustment_elo": {k: round(v, 1) for k, v in self.parts.items()},
        }


def _t(team: str) -> str:
    return _ALIASES.get(team, team)


@lru_cache(maxsize=512)
def _venue_geo(venue: str) -> tuple[float, float, str] | None:
    resolved = resolve_venue(venue)
    if resolved.latitude is None or resolved.longitude is None or not resolved.timezone:
        return None
    return float(resolved.latitude), float(resolved.longitude), str(resolved.timezone)


@lru_cache(maxsize=4096)
def _utc_offset_hours(tz: str, day: str) -> float | None:
    try:
        zone = ZoneInfo(_TZ_ALIASES.get(tz, tz))
        moment = datetime.fromisoformat(f"{day}T13:00:00").replace(tzinfo=zone)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    offset = moment.utcoffset()
    return offset.total_seconds() / 3600 if offset is not None else None


def win_prob(elo_diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-elo_diff / 400.0))


def _travel_and_tz(
    team_home: str | None, venue: str | None, day: str | None
) -> tuple[float, float]:
    if not team_home or not venue or team_home == venue:
        return 0.0, 0.0
    a, b = _venue_geo(team_home), _venue_geo(venue)
    if a is None or b is None:
        return 0.0, 0.0
    miles = haversine_miles(a[0], a[1], b[0], b[1])
    shift = 0.0
    if day:
        ob, oa = _utc_offset_hours(b[2], day), _utc_offset_hours(a[2], day)
        if ob is not None and oa is not None:
            shift = abs(ob - oa)
    return miles, shift


class SituationalElo:
    """Sequential Elo over games sorted by (season, week)."""

    def __init__(self, params: EloParams = ELO_V2) -> None:
        self.params = params
        self.ratings: dict[str, float] = {}
        self.home_venue: dict[str, str] = {}
        self.season: int | None = None

    def seed_home_venues(self, games: Sequence[Any]) -> None:
        for g in games:
            venue = getattr(g, "venue", None)
            if venue and not getattr(g, "neutral", False):
                self.home_venue.setdefault(_t(g.home), venue)

    def _roll_season(self, season: int) -> None:
        if self.season is not None and season != self.season:
            keep = 1 - self.params.revert
            self.ratings = {t: ELO_MEAN + (v - ELO_MEAN) * keep for t, v in self.ratings.items()}
        self.season = season

    def project(self, g: Any, qb_flags: tuple[int, int] = (0, 0)) -> EloProjection:
        """Pregame projection for ``g`` (reads only state built from prior games)."""
        p = self.params
        self._roll_season(g.season)
        h, a = _t(g.home), _t(g.away)
        rh, ra = self.ratings.get(h, ELO_MEAN), self.ratings.get(a, ELO_MEAN)
        neutral = bool(getattr(g, "neutral", False))
        venue = getattr(g, "venue", None)
        if not venue and not neutral:
            venue = self.home_venue.get(h)
        day = getattr(g, "gameday", None)
        h_miles, h_tz = _travel_and_tz(self.home_venue.get(h), venue, day)
        a_miles, a_tz = _travel_and_tz(self.home_venue.get(a), venue, day)
        rest_diff = max(
            -REST_CLIP_DAYS,
            min(REST_CLIP_DAYS, int(getattr(g, "home_rest", 7)) - int(getattr(g, "away_rest", 7))),
        )
        qh, qa = qb_flags
        parts = {
            "hfa": 0.0 if neutral else p.hfa,
            "qb": -p.qb * qh + p.qb * qa,
            "rest": p.rest * rest_diff,
            "travel": p.travel * (a_miles - h_miles) / 1000.0,
            "tz": p.tz * (a_tz - h_tz),
        }
        adj = sum(parts.values())
        diff = rh - ra + adj
        return EloProjection(
            home_elo=rh,
            away_elo=ra,
            adjustment=adj,
            home_spread_points=diff / ELO_PER_POINT,
            home_win_prob=win_prob(diff),
            parts=parts,
        )

    def update(self, g: Any, qb_flags: tuple[int, int] = (0, 0)) -> EloProjection:
        """Project ``g`` pregame, then apply its result (if completed)."""
        proj = self.project(g, qb_flags)
        venue = getattr(g, "venue", None)
        if venue and not getattr(g, "neutral", False):
            self.home_venue[_t(g.home)] = venue
        if g.home_score is None or g.away_score is None:
            return proj
        h, a = _t(g.home), _t(g.away)
        m = g.home_score - g.away_score
        dr = proj.home_spread_points * ELO_PER_POINT
        w = 1.0 if m > 0 else 0.5 if m == 0 else 0.0
        mult = math.log(abs(m) + 1) * 2.2 / ((dr if m > 0 else -dr) * 0.001 + 2.2)
        d = self.params.k * mult * (w - proj.home_win_prob)
        self.ratings[h] = proj.home_elo + d
        self.ratings[a] = proj.away_elo - d
        return proj


def fit(
    history: Sequence[Any],
    flags: Sequence[tuple[int, int]],
    params: EloParams = ELO_V2,
    *,
    schedule: Sequence[Any] = (),
) -> SituationalElo:
    """Run Elo over completed ``history`` (sorted by season, week) with QB-change flags.

    ``schedule`` (published games, results not used) seeds each team's home venue so
    travel is known before a team's first home game in the window.
    """
    elo = SituationalElo(params)
    elo.seed_home_venues([*history, *schedule])
    for g, f in zip(history, flags, strict=True):
        if g.home_score is None or g.away_score is None:
            continue
        elo.update(g, f)
    return elo
