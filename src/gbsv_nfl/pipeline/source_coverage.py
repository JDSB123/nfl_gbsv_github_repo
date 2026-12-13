"""Expose actual prior-week team-stat coverage separately from board generation time."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.models.stats_joint import _t as canonical_team

CoverageIndex = dict[str, dict[str, set[int]]]


def build_coverage_index(
    played: Iterable[GameRow], team_eff: Iterable[Any], snaps: Iterable[Any], season: int
) -> CoverageIndex:
    """Index completed schedule weeks and actual provider rows by team, not league maximum."""
    index: CoverageIndex = {"completed": {}, "pbp": {}, "snaps": {}}

    def add(source: str, team: str, week: int) -> None:
        index[source].setdefault(canonical_team(team), set()).add(week)

    for game in played:
        if game.season == season and game.completed:
            add("completed", game.home, game.week)
            add("completed", game.away, game.week)
    for row in team_eff:
        if row.season == season and row.plays > 0:
            add("pbp", row.offense, row.week)
    for row in snaps:
        if row.season == season and row.share > 0:
            add("snaps", row.team, row.week)
    return index


def game_source_coverage(target: GameRow, index: CoverageIndex) -> dict[str, Any]:
    """Compare the team-specific last completed prior week to provider coverage.

    A bye does not make data stale; a future or same-week row cannot certify prior-week
    coverage. This checks the latest expected week, not every play or provider timestamp.
    """
    teams: dict[str, Any] = {}
    statuses: list[str] = []
    for side, team in (("home", target.home), ("away", target.away)):
        key = canonical_team(team)
        completed = {w for w in index["completed"].get(key, set()) if w < target.week}
        expected = max(completed, default=None)
        sources: dict[str, Any] = {}
        for source in ("pbp", "snaps"):
            available = {w for w in index[source].get(key, set()) if w < target.week}
            latest = max(available, default=None)
            status = (
                "UNKNOWN" if expected is None else "CURRENT" if expected in available else "LAGGING"
            )
            statuses.append(status)
            sources[source] = {"latest_available_week": latest, "status": status}
        teams[side] = {
            "team": team,
            "latest_completed_prior_week": expected,
            "sources": sources,
        }
    status = (
        "LAGGING" if "LAGGING" in statuses else "UNKNOWN" if "UNKNOWN" in statuses else "CURRENT"
    )
    return {
        "schema": "completed_prior_week_coverage_v1",
        "season": target.season,
        "target_week": target.week,
        "status": status,
        "teams": teams,
    }


def publish_prediction_confidence(
    preview: dict[str, Any], prediction: dict[str, Any] | None
) -> None:
    """Publish outcome estimates without misrepresenting market-edge buckets as confidence.

    A numeric reliability grade requires held-out calibration by segment/market.
    No grade is manufactured from feed presence or a positive market edge.
    """
    pred = prediction or {}
    coverage = pred.get("source_coverage") or {}
    report = (pred.get("availability_input") or {}).get("injury_report")
    status = coverage.get("status", "UNKNOWN")
    blocked = (
        preview.get("qb_integrity_status") == "BLOCKED"
        or preview.get("weather_integrity_status") == "BLOCKED"
        or status == "LAGGING"
    )
    data_status = (
        "DEGRADED"
        if blocked
        else "PRIOR_WEEK_COVERED"
        if status == "CURRENT" and report is True
        else "UNVERIFIED"
    )
    rows = [("FG", preview)]
    rows.extend(
        (str(segment).upper(), row)
        for segment, row in (preview.get("segments") or {}).items()
        if isinstance(row, dict)
    )
    for segment, row in rows:
        field = "home_win_prob" if segment == "FG" else "stats_home_win_prob"
        value = row.get(field)
        probability = (
            float(value)
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and 0 <= value <= 1
            else None
        )
        row["prediction_confidence"] = {
            "schema": "prediction_confidence_v1",
            "stats_home_win_probability": probability,
            "probability_is_estimate": True,
            "data_status": data_status,
            "reliability_grade": None,
            "reliability_status": "OUT_OF_SAMPLE_GRADE_NOT_ESTABLISHED",
            "fire_rating_kind": "ESTIMATED_MARKET_EDGE_NOT_PREDICTIVE_CONFIDENCE",
        }
