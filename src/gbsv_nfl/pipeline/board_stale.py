"""Suppress edges and fire ratings priced against quotes older than 24h.

A 24h-old quote is not a price anyone can bet; showing an edge or fire rating against
it overstates value. The predicted score and the quote itself stay visible; only the
edge/fire fields derived from the stale quote are nulled and the market is flagged.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

STALE_QUOTE_MAX_AGE = timedelta(hours=24)

_FIELDS: dict[str, tuple[str, ...]] = {
    "spread": ("spread_edge_pts", "home_cover_edge_prob", "away_cover_edge_prob"),
    "total": ("total_edge_pts", "over_edge_prob", "under_edge_prob"),
    "moneyline": (
        "home_ml_edge_prob",
        "away_ml_edge_prob",
        "moneyline_best_edge_side",
        "moneyline_fire_rating",
        "research_moneyline_fire_rating",
    ),
}
for _team in ("home", "away"):
    _p = f"{_team}_team_total"
    _FIELDS[_p] = (
        f"{_p}_edge_pts",
        f"{_p}_over_edge_prob",
        f"{_p}_under_edge_prob",
        f"{_p}_best_edge_side",
        f"{_p}_fire_rating",
        f"research_{_p}_fire_rating",
    )
# The headline pick/fire is derived from the spread and total sides.
# Research fire is the same edge, so a stale quote removes it with official fire.
_AGGREGATE_FROM = {"spread", "total"}
_AGGREGATE = ("best_edge_side", "best_edge_prob", "fire_rating", "research_fire_rating")


def _parse(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo is not None else None


def stale_markets(
    cells: list[dict[str, Any]], now_utc: datetime, max_age: timedelta = STALE_QUOTE_MAX_AGE
) -> dict[str, set[str]]:
    """segment -> markets whose displayed quote is older than ``max_age``."""
    out: dict[str, set[str]] = {}
    for c in cells:
        if c.get("availability") != "AVAILABLE":
            continue
        ts = _parse(c.get("quote_timestamp_utc"))
        if ts is not None and now_utc - ts > max_age:
            out.setdefault(str(c.get("segment")), set()).add(str(c.get("market")))
    return out


def _suppress_row(row: dict[str, Any], markets: set[str]) -> None:
    for m in markets:
        for key in _FIELDS.get(m, ()):
            if key in row:
                row[key] = None
    if markets & _AGGREGATE_FROM:
        for key in _AGGREGATE:
            if key in row:
                row[key] = None
    if markets:
        row["stale_quote_markets"] = sorted(markets)
        # Explicit, machine-readable marker so the dashboard labels the line as stale
        # instead of presenting a months-old print as the current market.
        row["quote_status"] = "STALE_GT_24H"


def suppress_stale_edges(
    preview: dict[str, Any],
    cells: list[dict[str, Any]],
    now_utc: datetime,
    max_age: timedelta = STALE_QUOTE_MAX_AGE,
) -> dict[str, set[str]]:
    """Null edge/fire fields for stale quotes in the FG preview and each segment row."""
    stale = stale_markets(cells, now_utc, max_age)
    if not stale:
        return stale
    for c in cells:
        if str(c.get("market")) in stale.get(str(c.get("segment")), set()):
            c["edge"] = None
            c["expected_value"] = None
            warnings = c.get("warnings")
            if isinstance(warnings, list) and "STALE_QUOTE_GT_24H" not in warnings:
                warnings.append("STALE_QUOTE_GT_24H")
    _suppress_row(preview, stale.get("FG", set()))
    for seg, row in (preview.get("segments") or {}).items():
        if isinstance(row, dict):
            _suppress_row(row, stale.get(seg, set()))
    return stale
