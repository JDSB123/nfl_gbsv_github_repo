"""Publish a side for every displayed line, even when the edge is withheld.

Edges and fire ratings are withheld for 1H/1Q (no validated skill) and for quotes older
than 24h, and those paths also nulled ``best_edge_side``. The dashboard then had no side
for future weeks (e.g. BAL @ BUF) and fell back to rendering the home side. The side is
a pure function of the stats-only predicted score and the displayed line, so it is
always publishable; only the edge/fire stay withheld. With no line the side is
``"no_line"`` (``"no_prediction"`` when a line exists but no stats score), never a
default home side.
"""

from __future__ import annotations

import math
from typing import Any

from gbsv_nfl.pipeline.board_pricing import FG_SIGMA_MARGIN

NO_LINE = "no_line"
NO_PREDICTION = "no_prediction"
PUSH = "push"
BASIS_EDGE = "edge"
BASIS_PROJECTION = "projection_vs_line"


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _sign_side(diff: float | None, pos: str, neg: str) -> str | None:
    if diff is None:
        return None
    if abs(diff) < 1e-9:
        return PUSH
    return pos if diff > 0 else neg


def _margin(row: dict[str, Any]) -> float | None:
    m = _num(row.get("predicted_margin"))
    if m is not None:
        return m
    h, a = _num(row.get("predicted_home_score")), _num(row.get("predicted_away_score"))
    return None if h is None or a is None else h - a


def _total(row: dict[str, Any]) -> float | None:
    t = _num(row.get("predicted_total"))
    if t is not None:
        return t
    h, a = _num(row.get("predicted_home_score")), _num(row.get("predicted_away_score"))
    return None if h is None or a is None else h + a


def _american_implied(price: float) -> float:
    return 100.0 / (price + 100.0) if price > 0 else -price / (-price + 100.0)


def _ml_value_diff(row: dict[str, Any]) -> float | None:
    """Model home win prob minus the displayed price's no-vig home prob.

    The moneyline side is priced like every other side: the stats-only projection (its
    win probability, derived from the predicted score) against the price shown. The side
    is the team the projection says is underpriced, which is the same rule the pick card
    uses (``p_model_home`` vs ``p_market_home_no_vig`` on the board's displayed quote), so
    board and card always agree. Picking the projected winner instead disagreed with the
    card whenever a favourite was priced above its projected win probability.
    """
    p_model = _num(row.get("home_win_prob"))
    if p_model is None:
        # Same fallback as the card (``normal_cdf_of_predicted_margin``).
        margin = _margin(row)
        if margin is None:
            return None
        p_model = 0.5 * (1.0 + math.erf(margin / (FG_SIGMA_MARGIN * math.sqrt(2.0))))
    p_market = _num(row.get("market_home_ml_prob"))
    if p_market is None:
        home, away = _num(row.get("market_home_ml")), _num(row.get("market_away_ml"))
        if home is None or away is None or abs(home) < 100 or abs(away) < 100:
            return None
        h, a = _american_implied(home), _american_implied(away)
        p_market = h / (h + a)
    return p_model - p_market


def projection_sides(row: dict[str, Any]) -> dict[str, str]:
    """Side per market from predicted score vs displayed line (``no_line`` if no line)."""
    margin, total = _margin(row), _total(row)
    spread_line = _num(row.get("market_home_spread"))
    total_line = _num(row.get("market_total"))
    has_ml = row.get("market_home_ml") is not None and row.get("market_away_ml") is not None
    out: dict[str, str] = {}
    out["spread_side"] = (
        NO_LINE
        if spread_line is None
        else _sign_side(
            None if margin is None else margin + spread_line, "home_cover", "away_cover"
        )
        or NO_PREDICTION
    )
    out["total_side"] = (
        NO_LINE
        if total_line is None
        else _sign_side(None if total is None else total - total_line, "over", "under")
        or NO_PREDICTION
    )
    out["moneyline_side"] = (
        (_sign_side(_ml_value_diff(row), "home_ml", "away_ml") or NO_PREDICTION)
        if has_ml
        else NO_LINE
    )
    for team in ("home", "away"):
        p = f"{team}_team_total"
        line = _num(row.get(f"{p}_line"))
        score = _num(row.get(f"predicted_{team}_team_score"))
        out[f"{p}_side"] = (
            NO_LINE
            if line is None
            else _sign_side(None if score is None else score - line, "over", "under")
            or NO_PREDICTION
        )
    return out


_NO_SIDE = (NO_LINE, NO_PREDICTION)


def _fill(row: dict[str, Any], key: str, side: str) -> None:
    current = row.get(key)
    if current is not None and current not in _NO_SIDE and side not in _NO_SIDE:
        row[f"{key}_basis"] = BASIS_EDGE
        return
    row[key] = side
    row[f"{key}_basis"] = side if side in _NO_SIDE else BASIS_PROJECTION


_SPREAD_SIDES = ("home_cover", "away_cover")
_TOTAL_SIDES = ("over", "under")


def publish_row_sides(row: dict[str, Any]) -> None:
    """Publish per-market sides.

    ``best_edge_side`` stays the single headline (spread first, then total) for existing
    consumers. ``spread_best_edge_side`` and ``total_best_edge_side`` are dedicated
    per-market fields (with ``*_basis``) so the total side is never lost when the
    headline picks the spread.
    """
    sides = projection_sides(row)
    prior = row.get("best_edge_side")
    row.update(sides)
    for key, allowed in (
        ("spread_best_edge_side", _SPREAD_SIDES),
        ("total_best_edge_side", _TOTAL_SIDES),
    ):
        existing = row.get(key)
        if existing not in allowed:
            row[key] = prior if prior in allowed else None
    _fill(row, "spread_best_edge_side", sides["spread_side"])
    _fill(row, "total_best_edge_side", sides["total_side"])
    headline = next(
        (sides[k] for k in ("spread_side", "total_side") if sides[k] not in _NO_SIDE),
        NO_PREDICTION if NO_PREDICTION in (sides["spread_side"], sides["total_side"]) else NO_LINE,
    )
    if row.get("best_edge_side") not in (None, *_NO_SIDE) and headline in _NO_SIDE:
        headline = str(row["best_edge_side"])
    _fill(row, "best_edge_side", headline)
    _fill(row, "moneyline_best_edge_side", sides["moneyline_side"])
    for team in ("home", "away"):
        p = f"{team}_team_total"
        _fill(row, f"{p}_best_edge_side", sides[f"{p}_side"])


def publish_projection_sides(preview: dict[str, Any]) -> None:
    """FG preview and each 1H/1Q segment row (mutates in place)."""
    publish_row_sides(preview)
    for seg_row in (preview.get("segments") or {}).values():
        if isinstance(seg_row, dict):
            publish_row_sides(seg_row)
