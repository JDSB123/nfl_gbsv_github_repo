"""One canonical fire rating per market (``preview.fire_ratings``), 2026-11-22.

Before this, every preview row carried two competing numbers per market: an
"official" ``*fire_rating`` (forced to 1 when the eligibility gate withholds the
market) and a ``research_*fire_rating`` (the same bucket before the gate). Spread and
total also had no rating of their own: both read the headline ``fire_rating`` /
``research_fire_rating``, the bucket of whichever of the two had the larger edge, so a
total row could show the spread's rating.

``fire_ratings[market]`` is now the single rating, computed one way for every market
and segment:

* ``rating``: ``board_pricing.fire(edge_prob)`` (1-5) for a positive ``edge_prob``, the
  calibrated model P(side | no push) minus the two-way no-vig market P on the
  displayed line, for the side the projection picks (``*_best_edge_side``).
  ``None`` when there is no positive edge to rate (edge <= 0 at the price, no line or
  price pair, projection on the line, stale quote, QB/weather data block, or a 1H/1Q
  edge withheld for no validated skill); ``reason`` names which. ``edge_prob`` is
  still published for a non-positive edge.
* ``status``: gating is a flag, not a second rating. ``OFFICIAL_ELIGIBLE`` when the
  pick path's eligibility gate (``fire_eligibility.fire_gate``) passes, ``LIVE`` when
  it withholds the market only for model validation and live fires are on (owner
  decision 2026-12-05, ``tracking.live_mode``: a live pick at rating >= 2, paper stake),
  ``RESEARCH_ONLY`` for that case with the kill switch, ``UNRATED`` when ``rating`` is
  None. Official bets come from the pick card.

The legacy flat fields are unchanged and deprecated (see MODEL_OUTPUTS.md).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from gbsv_nfl.pipeline.board_pricing import FIRE_CUTS, NO_SIGNAL_BEYOND_MARKET, fire
from gbsv_nfl.pipeline.fire_eligibility import fire_gate

FIRE_RATINGS_SCHEMA = "fire_ratings_v1"
FIRE_RATING_METHOD = (
    "board_pricing.fire(edge_prob); edge_prob = calibrated model P(side | no push) - "
    "two-way no-vig market P on the displayed line; cuts "
    + ", ".join(f">={cut:.2f}->{rating}" for cut, rating in FIRE_CUTS)
    + ", else 1"
)
OFFICIAL_ELIGIBLE = "OFFICIAL_ELIGIBLE"
RESEARCH_ONLY = "RESEARCH_ONLY"
UNRATED = "UNRATED"
# Owner decision 2026-12-05 (tracking.live_mode): a rating withheld only because the model is
# not proven against the line is served LIVE (official pick at rating >= 2, paper stake).
LIVE = "LIVE"

_OVER_UNDER = frozenset({"over", "under"})

# Short display text for ``reason`` codes (the dashboard shows ``label``).
REASON_LABELS: dict[str, str] = {
    "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET": "Research only: model not proven against the line",
    "REQUIRES_REVALIDATION": "Research only: model awaiting revalidation",
    "MODEL_QUALITY_STUB": "Research only: model quality not validated",
    "NO_VALIDATED_SKILL": "Not rated: no validated skill for this segment",
    "QB_DATA_QUALITY_BLOCK": "Not rated: QB data blocked",
    "WEATHER_DATA_QUALITY_BLOCK": "Not rated: weather data blocked",
    "STALE_QUOTE_GT_24H": "Not rated: quote older than 24h",
    "NO_LINE": "Not rated: no line",
    "NO_PREDICTION": "Not rated: no projection",
    "PROJECTION_ON_LINE": "Not rated: projection equals the line",
    "NO_TWO_SIDED_PRICE": "Not rated: no two-sided price",
    "NO_POSITIVE_EDGE": "Not rated: no positive edge at this price",
    NO_SIGNAL_BEYOND_MARKET: "Not rated: model adds no information beyond the market price",
    "NO_RECORD": "Not rated",
}


def _label(
    status: str, reason: str | None, rating: int | None = None, market: str | None = None
) -> str:
    if status == OFFICIAL_ELIGIBLE:
        return "Official-eligible"
    if status == LIVE:
        from gbsv_nfl.tracking import live_mode

        needed = live_mode.min_live_rating(market or "")
        return "Live pick" if (rating or 0) >= needed else "Live"
    if reason in REASON_LABELS:
        return REASON_LABELS[reason]
    return "Research only" if status == RESEARCH_ONLY else "Not rated"


def _edge_key(prefix: str) -> Callable[[str], str]:
    return lambda side: f"{prefix}{side}_edge_prob"


# market -> (side field, allowed sides, edge field for a side, eligibility target)
MARKETS: dict[str, tuple[str, frozenset[str], Callable[[str], str], str]] = {
    "spread": (
        "spread_best_edge_side",
        frozenset({"home_cover", "away_cover"}),
        _edge_key(""),
        "home_cover",
    ),
    "total": ("total_best_edge_side", _OVER_UNDER, _edge_key(""), "over"),
    "moneyline": (
        "moneyline_best_edge_side",
        frozenset({"home_ml", "away_ml"}),
        _edge_key(""),
        "home_win",
    ),
    "home_team_total": (
        "home_team_total_best_edge_side",
        _OVER_UNDER,
        _edge_key("home_team_total_"),
        "home_team_total",
    ),
    "away_team_total": (
        "away_team_total_best_edge_side",
        _OVER_UNDER,
        _edge_key("away_team_total_"),
        "away_team_total",
    ),
}


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def no_market_signal(row: dict[str, Any], market: str) -> bool:
    """True when the row says this market's live calibration slope is 0 (value P = market P)."""
    # The FG preview's dict covers spread and total only; team totals publish flattened
    # ``{side}_team_total_value_signal_status`` fields, so fall back to those.
    status = row.get("value_signal_status")
    if isinstance(status, dict) and market in status:
        return status.get(market) == NO_SIGNAL_BEYOND_MARKET
    return row.get(f"{market}_value_signal_status") == NO_SIGNAL_BEYOND_MARKET


def _unrated_reason(row: dict[str, Any], market: str, side: Any) -> str:
    if row.get("qb_integrity_status") == "BLOCKED":
        return "QB_DATA_QUALITY_BLOCK"
    if row.get("weather_integrity_status") == "BLOCKED":
        return "WEATHER_DATA_QUALITY_BLOCK"
    if market in (row.get("stale_quote_markets") or []):
        return "STALE_QUOTE_GT_24H"
    if row.get("edge_status") == "NO_VALIDATED_SKILL":
        return "NO_VALIDATED_SKILL"
    if side == "no_line":
        return "NO_LINE"
    if side == "no_prediction":
        return "NO_PREDICTION"
    if side == "push":
        return "PROJECTION_ON_LINE"
    return "NO_TWO_SIDED_PRICE"


def market_fire(row: dict[str, Any], market: str, *, segment: str) -> dict[str, Any]:
    """Canonical rating + gate status for one market of one preview row."""
    side_key, allowed, edge_key, target = MARKETS[market]
    side = row.get(side_key)
    picked = side if side in allowed else None
    edge = _num(row.get(edge_key(picked))) if picked else None
    # Rate only a side the model actually favours against the price: the side comes
    # from projection vs line, and its probability edge can still be <= 0 (the price
    # is shaded past the projection). ``fire()`` would call that 1; it is unrated.
    rating = fire(edge) if edge is not None and edge > 0 else None
    if rating is None:
        if edge is not None:
            reason = (
                NO_SIGNAL_BEYOND_MARKET if no_market_signal(row, market) else "NO_POSITIVE_EDGE"
            )
        else:
            reason = _unrated_reason(row, market, side)
        return {
            "rating": None,
            "side": picked,
            "edge_prob": None if edge is None else round(edge, 4),
            "status": UNRATED,
            "official_eligible": False,
            "reason": reason,
            "label": _label(UNRATED, reason),
        }
    from gbsv_nfl.tracking import live_mode

    eligible, gate_reason = fire_gate(row, segment=segment, target=target)
    status = OFFICIAL_ELIGIBLE if eligible else RESEARCH_ONLY
    gate_reason = None if eligible else gate_reason
    live = (
        not eligible
        and live_mode.enabled()
        and gate_reason in live_mode.MODEL_VALIDATION_REASONS
    )
    if live:
        status = LIVE
    block: dict[str, Any] = {
        "rating": rating,
        "side": picked,
        "edge_prob": round(edge, 4) if edge is not None else None,
        "status": status,
        "official_eligible": bool(eligible),
        "reason": None if live else gate_reason,
        "label": _label(status, gate_reason, rating, market),
    }
    if live:
        pick = rating >= live_mode.min_live_rating(market)
        block.update(
            live_pick=pick,
            stake_type=live_mode.STAKE_TYPE if pick else None,
            stake_units=live_mode.STAKE_UNITS if pick else None,
            live_decision=live_mode.OWNER_DECISION,
            validated_vs_market=False,
            validation_status=gate_reason,
        )
    return block


def row_fire_ratings(row: dict[str, Any], *, segment: str) -> dict[str, dict[str, Any]]:
    return {m: market_fire(row, m, segment=segment) for m in MARKETS}


def publish_canonical_fire(preview: dict[str, Any]) -> None:
    """Attach ``fire_ratings`` to the FG preview and each 1H/1Q segment row (in place).

    Run last, after stale-quote suppression, side publication and the QB/weather
    integrity blocks, so the rating reflects exactly the edges that are served.
    """
    if not isinstance(preview, dict):
        return
    preview["fire_ratings_schema"] = FIRE_RATINGS_SCHEMA
    preview["fire_rating_method"] = FIRE_RATING_METHOD
    preview["fire_ratings"] = row_fire_ratings(preview, segment="FG")
    for seg, row in (preview.get("segments") or {}).items():
        if isinstance(row, dict):
            row["fire_ratings"] = row_fire_ratings(row, segment=str(seg).upper())
