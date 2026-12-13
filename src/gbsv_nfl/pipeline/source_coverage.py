"""Expose actual prior-week team-stat coverage separately from board generation time."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.models.stats_joint import _t as canonical_team
from gbsv_nfl.pipeline.forecast_weather import FILL_REFRESH_AFTER, SOURCE

CoverageIndex = dict[str, dict[str, set[int]]]


def completed_team_keys(
    played: Iterable[GameRow], season: int
) -> set[tuple[int, str]]:
    """Current-season team-weeks certified final by the schedule."""
    return {
        (game.week, canonical_team(team))
        for game in played
        if game.season == season and game.completed
        for team in (game.home, game.away)
    }


def completed_stat_rows(
    rows: Iterable[Any],
    season: int,
    completed: set[tuple[int, str]],
    *,
    team_field: str = "team",
    opponent_field: str | None = None,
) -> list[Any]:
    """Keep historical rows and current-season rows for completed team-weeks only."""
    return [
        row
        for row in rows
        if row.season < season
        or (
            row.season == season
            and (row.week, canonical_team(getattr(row, team_field))) in completed
            and (
                opponent_field is None
                or (row.week, canonical_team(getattr(row, opponent_field))) in completed
            )
        )
    ]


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


def injury_team_coverage(target: GameRow, injuries: Iterable[Any]) -> dict[str, Any]:
    """Report rows by team and exact target week; no rows is unknown, not healthy."""
    rows = list(injuries)
    result: dict[str, Any] = {}
    for side, team in (("home", target.home), ("away", target.away)):
        key = canonical_team(team)
        mine = [
            row for row in rows
            if row.season == target.season and row.week == target.week
            and canonical_team(str(
                getattr(row, "team_id", None) or getattr(row, "team", "")
            )) == key
        ]
        result[side] = {
            "team": team,
            "report_rows": len(mine),
            "status": "ROWS_PRESENT" if mine else "UNKNOWN",
        }
    return result


def retrieval_provenance(stamp: datetime | None, now: datetime) -> dict[str, Any]:
    """Describe retrieval/aggregate creation, never claim the provider published at that time."""
    age = None if stamp is None else (now - stamp).total_seconds()
    return {
        "retrieved_or_built_at_utc": None if stamp is None else stamp.isoformat(),
        "age_seconds": None if age is None or age < 0 else round(age, 1),
        "provider_published_at_utc": None,
    }


def weather_freshness(weather: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    """Classify forecast age using the same six-hour refresh target as the weather worker."""
    stamp: datetime | None = None
    raw = weather.get("ingested_at_utc")
    if weather.get("source") == SOURCE and isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is not None:
                stamp = parsed.astimezone(UTC)
        except ValueError:
            pass
    age = None if stamp is None else (now - stamp).total_seconds()
    if age is None or age < 0:
        status = "UNKNOWN"
    elif age > FILL_REFRESH_AFTER.total_seconds():
        status = "STALE"
    else:
        status = "FRESH"
    return {
        **retrieval_provenance(stamp, now),
        "status": status,
        "max_age_seconds": FILL_REFRESH_AFTER.total_seconds(),
    }


def source_coverage_summary(games: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Board-wide counts of the actual game diagnostics; unknown is not current."""
    counts: dict[str, int] = {"CURRENT": 0, "LAGGING": 0, "UNKNOWN": 0}
    weather: dict[str, int] = {}
    lagging: list[str] = []
    source_counts = {
        source: {"CURRENT": 0, "LAGGING": 0, "UNKNOWN": 0}
        for source in ("pbp", "snaps")
    }
    for entry in games:
        pred = entry.get("prediction") or {}
        status = (pred.get("source_coverage") or {}).get("status", "UNKNOWN")
        status = status if status in counts else "UNKNOWN"
        counts[status] += 1
        if status == "LAGGING":
            lagging.append(str((entry.get("game") or {}).get("game_id", "")))
        teams = (pred.get("source_coverage") or {}).get("teams") or {}
        for side in ("home", "away"):
            sources = (teams.get(side) or {}).get("sources") or {}
            for source, tally in source_counts.items():
                source_status = (sources.get(source) or {}).get("status", "UNKNOWN")
                tally[source_status if source_status in tally else "UNKNOWN"] += 1
        wx = (pred.get("weather_freshness") or {}).get("status", "UNKNOWN")
        weather[wx] = weather.get(wx, 0) + 1
    return {
        "prior_week_coverage_counts": counts,
        "freshness_status": (
            "LAGGING" if counts["LAGGING"] else "UNKNOWN" if counts["UNKNOWN"] else
            "CURRENT" if counts["CURRENT"] else "NO_GAMES"
        ),
        "team_source_counts": source_counts,
        "lagging_game_ids": lagging,
        "weather_freshness_counts": weather,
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
    availability = pred.get("availability_input") or {}
    report = availability.get("injury_report")
    team_reports = availability.get("team_reports") or {}
    both_teams = all(
        (team_reports.get(side) or {}).get("status") == "ROWS_PRESENT"
        for side in ("home", "away")
    )
    status = coverage.get("status", "UNKNOWN")
    wx = (pred.get("weather_freshness") or {}).get("status", "UNKNOWN")
    blocked = (
        preview.get("qb_integrity_status") == "BLOCKED"
        or preview.get("weather_integrity_status") == "BLOCKED"
        or status == "LAGGING"
        or (preview.get("weather_integrity_status") == "AVAILABLE" and wx == "STALE")
    )
    data_status = (
        "DEGRADED"
        if blocked
        else "PRIOR_WEEK_COVERED"
        if status == "CURRENT"
        and report is True
        and both_teams
        and (
            preview.get("weather_integrity_status") != "AVAILABLE" or wx == "FRESH"
        )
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
