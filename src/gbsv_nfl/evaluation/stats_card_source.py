"""One projection source for the pick card: the board's stats-only predicted scores.

The pick card used to price the market-input baseline family (``predictions.json``:
ridge market-anchor regressions + ``context_market_injury_h2h_v6`` classifiers). Those
targets are fit independently, use market lines as inputs, and disagreed with the board's
``stats_ensemble_v5_joint`` predicted score in 24/32 games on 2026-10-18 (see
``docs/audits/reconciliation_2026-10-18.md``).

This module overlays every card target with the board's published scores so the board
and card show one predicted score per game. Market lines are only used downstream for
pricing, edge and CLV. Promotion metadata (model_quality, variant, feature policy) is
kept from the artifact row so the existing promotion gates are unchanged; a game the
board has not projected gets no projection rather than falling back to the market family.
"""

from __future__ import annotations

import math
from typing import Any

from gbsv_nfl.pipeline.board_preview_segments import _sigmas
from gbsv_nfl.pipeline.board_pricing import FG_SIGMA_MARGIN, FG_SIGMA_TOTAL

STATS_FAMILY = "stats_ensemble_v5_joint"
STATS_SOURCE = "board_stats_ensemble"
# Card rows carry the board's stats provenance, never the market-anchor artifact's label.
STATS_QUALITY = "stats_ensemble_v5_joint_board"
ML_FROM_SCORE = "normal_cdf_of_predicted_margin"
MARKET_ANCHOR_MARKERS = ("market_anchor", "market_blend")

# target -> (segment, market)
_TARGETS: dict[str, tuple[str, str]] = {
    "home_cover_1q": ("1Q", "spread"),
    "over_1q": ("1Q", "total"),
    "home_win_1q": ("1Q", "moneyline"),
    "away_team_total_1q": ("1Q", "away_team_total"),
    "home_team_total_1q": ("1Q", "home_team_total"),
    "home_cover_1h": ("1H", "spread"),
    "over_1h": ("1H", "total"),
    "home_win_1h": ("1H", "moneyline"),
    "away_team_total_1h": ("1H", "away_team_total"),
    "home_team_total_1h": ("1H", "home_team_total"),
    "home_cover": ("FG", "spread"),
    "over": ("FG", "total"),
    "home_win": ("FG", "moneyline"),
    "fg_home_win": ("FG", "moneyline"),
    "away_team_total": ("FG", "away_team_total"),
    "home_team_total": ("FG", "home_team_total"),
}


def _f(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def board_previews(board: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for g in (board or {}).get("games") or []:
        gid = (g.get("game") or {}).get("game_id")
        if isinstance(gid, str) and isinstance(g.get("preview"), dict):
            out[gid] = g["preview"]
    return out


def segment_row(preview: dict[str, Any], segment: str) -> dict[str, Any]:
    if segment == "FG":
        return preview
    seg = (preview.get("segments") or {}).get(segment)
    return seg if isinstance(seg, dict) else {}


_LINE_KEYS = {
    "spread": "market_home_spread",
    "total": "market_total",
    "home_team_total": "home_team_total_line",
    "away_team_total": "away_team_total_line",
}


def board_line(preview: dict[str, Any], segment: str, market: str) -> float | None:
    """The exact quote the board summary shows for this cell (None for moneyline/unquoted)."""
    key = _LINE_KEYS.get(market)
    return None if key is None else _f(segment_row(preview, segment).get(key))


def has_stats_source(preview: dict[str, Any], segment: str) -> bool:
    """A segment is servable only when the board projected it from the stats model."""
    row = segment_row(preview, segment)
    if _f(row.get("predicted_home_score")) is None or _f(row.get("predicted_away_score")) is None:
        return False
    model_id = row.get("model_id") or preview.get("model_id")
    return isinstance(model_id, str) and model_id.startswith("stats_")


def stats_projection(preview: dict[str, Any], segment: str, market: str) -> dict[str, Any] | None:
    """mu/sigma (regression) or p (moneyline) for one cell from the board's predicted score."""
    row = segment_row(preview, segment)
    h, a = _f(row.get("predicted_home_score")), _f(row.get("predicted_away_score"))
    if h is None or a is None:
        return None
    sig = _sigmas(segment.lower())
    margin_sd = FG_SIGMA_MARGIN if segment == "FG" else sig["margin"]
    total_sd = FG_SIGMA_TOTAL if segment == "FG" else sig["total"]
    if market == "moneyline":
        # Derived from the predicted score only (never a market-blended probability).
        p = 0.5 * (1.0 + math.erf((h - a) / (margin_sd * math.sqrt(2.0))))
        p = min(max(round(p, 6), 1e-4), 1 - 1e-4)
        return {
            "model_kind": "classification",
            "p_calibrated": p,
            "mu": None,
            "sigma": None,
            "probability_method": ML_FROM_SCORE,
        }
    mu, sd = {
        "spread": (h - a, margin_sd),
        "total": (h + a, total_sd),
        "home_team_total": (h, sig["team"]),
        "away_team_total": (a, sig["team"]),
    }[market]
    return {
        "model_kind": "regression",
        "mu": round(mu, 4),
        "sigma": round(sd, 4),
        "p_calibrated": None,  # never carry the market family's probability forward
    }


def overlay_stats_predictions(
    prediction_by_game_target: dict[str, dict[str, dict[str, Any]]],
    board: dict[str, Any],
    game_ids: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Replace every card projection with the board's stats-only score (never the market family)."""
    previews = board_previews(board)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for gid in game_ids:
        artifact = prediction_by_game_target.get(gid, {})
        preview = previews.get(gid)
        targets: dict[str, dict[str, Any]] = {}
        for target, (segment, market) in _TARGETS.items():
            base = artifact.get(target)
            if base is None or preview is None:
                continue  # no artifact row -> existing "missing prediction" gate; no board -> none
            if not has_stats_source(preview, segment):
                continue  # e.g. 1Q spread with no stats source -> unavailable on the card
            proj = stats_projection(preview, segment, market)
            if proj is None:
                continue
            artifact_quality = str(base.get("model_quality") or "")
            leaked = any(m in artifact_quality for m in MARKET_ANCHOR_MARKERS)
            targets[target] = {
                **base,
                **proj,
                "p_raw": proj.get("p_calibrated"),
                # Same quote as the board summary for this run; never the artifact's line.
                "line_used": board_line(preview, segment, market),
                "artifact_line_used": base.get("line_used"),
                "model_feature_family": STATS_FAMILY,
                "projection_source": STATS_SOURCE,
                "board_model_id": preview.get("model_id"),
                "artifact_feature_family": base.get("model_feature_family"),
                "artifact_model_quality": base.get("model_quality"),
                # Never serve a market-anchor row's identity on the card.
                "model_quality": STATS_QUALITY if leaked else base.get("model_quality"),
                "market_inputs_used": bool(preview.get("market_inputs_used", False)),
            }
        out[gid] = targets
    return out
