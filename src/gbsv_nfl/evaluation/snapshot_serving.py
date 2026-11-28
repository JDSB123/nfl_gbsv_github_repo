"""Read-time eligibility for published pick cards; stored observations stay immutable."""

from __future__ import annotations

import copy
import math
from datetime import UTC, datetime
from typing import Any


def _utc(value: Any) -> datetime | None:
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return result.astimezone(UTC) if result.utcoffset() is not None else None


def _quote_reason(quote_time: datetime | None, age: float | None, limit: float) -> str:
    """Name the exact quote failure; one combined phrase hid which check fired."""
    if quote_time is None or age is None:
        return "two-sided market quote is missing"
    if age < 0:
        return "two-sided market quote is future-dated"
    return f"two-sided market quote is stale (older than {limit / 3600:g}h)"


def serve_pick_card(
    payload: dict[str, Any], now: datetime, *, max_snapshot_age_seconds: float
) -> dict[str, Any]:
    """Recheck every recommendation at serving time, including cache hits.

    Keep all 15 rows and their published provenance, but expire decisions after
    kickoff, after the snapshot SLA, or after the card's configured quote SLA.
    This transformation performs no provider, storage, or model computation.
    """
    result = copy.deepcopy(payload)
    generated = _utc(result.get("snapshot_generated_at_utc", result.get("generated_at_utc")))
    age = (now - generated).total_seconds() if generated else None
    stale = age is None or not 0 <= age <= max_snapshot_age_seconds
    quote_window = result.get("quote_window") or {}
    try:
        quote_limit = float(quote_window.get("max_quote_age_hours", 8)) * 3600
    except (ValueError, TypeError):
        quote_limit = 0.0
    if not math.isfinite(quote_limit) or quote_limit < 0:
        quote_limit = 0.0

    result["served_at_utc"] = now.isoformat()
    result["snapshot_freshness"] = {
        "status": "STALE" if stale else "FRESH",
        "age_seconds": age,
        "max_age_seconds": max_snapshot_age_seconds,
    }
    if stale:
        result["serving_status"] = "STALE_RESEARCH_ONLY"
        result["staking_ready"] = False
    rows = result.get("games") or []
    by_cell: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    by_game: dict[str, list[dict[str, Any]]] = {}
    fresh_cells = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        kickoff = _utc(row.get("kickoff_utc"))
        quote_time = _utc(row.get("market_quote_asof_utc", row.get("quote_timestamp_utc")))
        quote_age = (now - quote_time).total_seconds() if quote_time else None
        quote_fresh = quote_age is not None and 0 <= quote_age <= quote_limit
        reasons: list[str] = []
        if stale:
            reasons.append("published snapshot exceeded its freshness limit")
        if kickoff is None:
            reasons.append("kickoff timestamp is unavailable")
        elif kickoff <= now:
            reasons.append("game has started; pregame recommendation expired")
        if not quote_fresh:
            reasons.append(_quote_reason(quote_time, quote_age, quote_limit))
        row["quote_age_seconds"] = quote_age
        row["serving_eligible"] = not reasons
        row["serving_block_reasons"] = reasons
        row["market_freshness"] = (
            "STALE_SNAPSHOT" if stale else "FRESH" if quote_fresh else "NO_FRESH_ODDS"
        )
        if reasons:
            for key in ("decision", "pick", "edge", "rating", "rating_stars"):
                if key in row:
                    row.setdefault(f"published_{key}", row[key])
            row["decision"] = "DATA_QUALITY_BLOCK"
            row["pick"] = None
            row["edge"] = None
            for key in ("rating", "rating_stars"):
                if key in row:
                    row[key] = None
            row["reason"] = "; ".join(reasons)
            row["block_reasons"] = list(
                dict.fromkeys([*(row.get("block_reasons") or []), *reasons])
            )
        else:
            fresh_cells += 1
        cell_key = (row.get("game_id"), row.get("segment"), row.get("market"))
        by_cell[cell_key] = row
        by_game.setdefault(str(row.get("game_id")), []).append(row)

    for list_name, count_name, decisions in (
        ("tracking_leans", "tracking_lean_count", ("LEAN",)),
        ("official_bets", "official_bet_count", ("BET",)),
        ("picks", "pick_count", ("LEAN", "BET")),
    ):
        current = []
        for item in result.get(list_name) or []:
            item_key = (item.get("game_id"), item.get("segment"), item.get("market"))
            row = by_cell.get(item_key)
            if row and row["serving_eligible"] and row.get("decision") in decisions:
                current.append(copy.deepcopy(row))
        result[list_name] = current
        result[count_name] = len(current)
    blocked = [row for row in rows if row.get("decision") == "DATA_QUALITY_BLOCK"]
    result["blocked_count"] = len(blocked)
    reason_counts: dict[str, int] = {}
    for row in blocked:
        reason = str(row.get("reason"))
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    result["blocked_reasons"] = reason_counts

    summary = result.get("human_summary")
    if isinstance(summary, dict):
        old_freshness = summary.get("odds_freshness") or {}
        summary.setdefault("published_odds_freshness", copy.deepcopy(old_freshness))
        summary["odds_freshness"] = {
            "status": "STALE_SNAPSHOT" if stale else "FRESH" if fresh_cells else "NO_FRESH_ODDS",
            "message": (
                "Published snapshot is stale; recommendations are withheld."
                if stale
                else f"{fresh_cells} pregame market cells have current quotes at serving time."
            ),
            "fresh_market_cell_count": fresh_cells,
            "window_hours": quote_limit / 3600,
        }
        summary["action"] = "BET_AVAILABLE" if result["official_bet_count"] else "NO_BET"
        summary["headline"] = (
            "Published snapshot is stale; no current recommendations."
            if stale
            else f"{result['official_bet_count']} official bets; "
            f"{result['tracking_lean_count']} current research leans."
        )
        summary["games"] = [
            {
                "game_id": gid,
                "matchup": f"{group[0].get('away_team_id')} @ {group[0].get('home_team_id')}",
                "kickoff_central": group[0].get("kickoff_central"),
                "status": "Current research card"
                if any(r["serving_eligible"] for r in group)
                else "No current recommendation",
                "blocked_markets": sum(r["decision"] == "DATA_QUALITY_BLOCK" for r in group),
                "lean_markets": sum(r["decision"] == "LEAN" for r in group),
                "bet_markets": sum(r["decision"] == "BET" for r in group),
                "why": None if any(r["serving_eligible"] for r in group) else group[0]["reason"],
            }
            for gid, group in by_game.items()
        ]

    for game in (result.get("model_diagnostics") or {}).get("games", []):
        for cell in game.get("cells", []):
            row = by_cell.get((game.get("game_id"), cell.get("segment"), cell.get("market")))
            if row and not row["serving_eligible"]:
                cell["decision"] = row["decision"]
                cell["reason"] = row["reason"]
                context = cell.get("quote_context")
                if isinstance(context, dict):
                    context["available"] = False
                    context["reason"] = row["reason"]
        game["blocked_cell_count"] = sum(
            cell.get("decision") == "DATA_QUALITY_BLOCK" for cell in game.get("cells", [])
        )

    projection = result.get("model_projection")
    if isinstance(projection, dict):
        for game in projection.get("games", []):
            matching = [
                row
                for row in rows
                if f"{row.get('away_team_id')} @ {row.get('home_team_id')}" == game.get("matchup")
                and row.get("kickoff_central") == game.get("kickoff_central")
            ]
            eligible = {
                (r.get("segment"), r.get("market")) for r in matching if r["serving_eligible"]
            }
            for cell in game.get("projections", []):
                if (cell.get("segment"), cell.get("market")) not in eligible:
                    if cell.get("status") == "ACTIONABLE":
                        cell["status"] = "RESEARCH_ONLY"
                    cell["serving_eligible"] = False
        projection["validated_actionable_count"] = sum(
            c.get("status") == "ACTIONABLE"
            for g in projection.get("games", [])
            for c in g.get("projections", [])
        )
        if stale:
            projection["headline"] = "Historical model projections; snapshot requires refresh."
        else:
            projection["headline"] = (
                f"{projection['validated_actionable_count']} market(s) remain actionable "
                "with current pregame quotes; other projections are for research."
            )
    return result
