"""Per-segment preview fields published on ``games[].preview`` (additive).

Published shape (``attach_dashboard_preview``)::

    preview.segments["1H" | "1Q"] = flat row, same field names as the FG preview
        (spread/total/moneyline) plus {home,away}_team_total_* fields
    preview.{home,away}_team_total_*  # FG team totals, inline on the FG preview

Internal blocks come from ``build_preview_segments`` keyed 1h/1q/fg by market.
board_preview.py (FG spread/total) is never modified here.

Model side (stats-only; market lines are never inputs): the stats ensemble's
predicted home/away FG points are scaled to segment means with historical
segment shares and priced by a seeded Monte Carlo of integer segment scores
(normal residuals with per-segment SDs and home/away correlation), the same
segment-pricing idea as the elo538 ``mc_main`` research script. Constants were
fit on 3,106 nflverse games 2015-2026 (period scores vs stats-only predictions).
Probabilities are conditional on no push (push_prob reported separately).

Market side: latest pre-kickoff quotes for the cell, main books first
(pinnacle, draftkings, fanduel, betmgm, williamhill_us), both sides from the
same book at the same line, two-way no-vig (p_i / (p_home + p_away)), median
across books at the line quoted by the most books. Both sides must share the
provider timestamp and raw snapshot. A one-sided quote can remain visible, with
no-vig probability and edge unavailable.

Staking: always ``PASS_GATE_NOT_MET``. Fire rating uses per-segment/market thresholds.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections.abc import Sequence
from datetime import datetime
from typing import Any, cast

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.sharp_square import cell_quotes
from gbsv_nfl.models.segment_scores import (
    SCORE_LABEL,
    SEGMENT_SCORE_MODEL_ID,
    VALIDATION_STATUS,
)
from gbsv_nfl.pipeline.board_pricing import (
    FG_ML_CALIBRATION_METHOD,
    NO_SIGNAL_BEYOND_MARKET,
    cover_probs,
    fg_moneyline_slope,
    fire,
    has_market_signal,
    market_anchored_prob,
    market_relative_prob,
    research_fire,
)
from gbsv_nfl.pipeline.fire_eligibility import is_fire_eligible
from gbsv_nfl.pricing.snapshots import latest_two_sided_quotes, market_sides

MAIN_BOOKS: tuple[str, ...] = ("pinnacle", "draftkings", "fanduel", "betmgm", "williamhill_us")
STAKING_POLICY = "PASS_GATE_NOT_MET"
SEGMENT_MODEL_ID = "stats_segment_mc_v1"
N_SIMS = 10_000
# segment: (home share of FG pred, away share, home resid sd, away resid sd, rho)
# 1H/1Q shares refit 2026-11-29 (docs/decisions/ADR_MODEL_FIXES_ROUND2.md, rule segment_shares):
# ratio of means on 2016-22 against the served FG projection (pregame replay, QB stacks
# dropped); adopted because on 2023-25 no NLL (home/away/margin/total) and not |margin bias|
# got worse beyond 1.96 SE. SDs and rho unchanged. The shares scale the FG projection only when
# the direct 1H/1Q ridge scores are unavailable (fallback path).
# Evidence: docs/evaluation/model_fixes_2026-11-29/segment_shares/results.json.
# Rollback shares: 1h (0.5244, 0.4866), 1q (0.2052, 0.1861).
SEGMENT_PARAMS: dict[str, tuple[float, float, float, float, float]] = {
    "fg": (1.0, 1.0, 9.466, 9.285, 0.051),  # team totals must sum to the game score
    "1h": (0.5175, 0.4814, 6.901, 6.727, -0.149),
    "1q": (0.2036, 0.1822, 4.450, 4.221, -0.164),
}

# Platt recalibration of the raw MC P(side | no push): p = sigmoid(a * logit(p_raw) + b),
# fit per segment/market on 2023-24 (closing two-way no-vig main-book lines for 1H/1Q
# spread/total; FG moneyline from nflverse closes; team totals at a synthetic line =
# nearest .5 to the FG-close-implied team score x segment share). Slopes are clamped >= 0.
# Raw MC skewed home/over (e.g. 1Q total mean P(over) 0.598 vs 0.482 realised); 2025
# holdout Brier improves in every market after recalibration. 1H/1Q moneyline reuse the
# segment spread coefficients (no historical segment ML prices).
SEGMENT_CALIBRATION: dict[tuple[str, str], tuple[float, float]] = {
    ("1h", "moneyline"): (0.0601, 0.0142),
    ("1h", "spread"): (0.0601, 0.0142),
    ("1h", "team_total"): (0.2603, -0.0271),
    ("1h", "total"): (0.6703, -0.037),
    ("1q", "moneyline"): (0.1569, -0.0821),
    ("1q", "spread"): (0.1569, -0.0821),
    ("1q", "team_total"): (0.0, -0.1826),
    ("1q", "total"): (0.564, -0.2812),
    ("fg", "moneyline"): (0.9934, -0.0499),
    # Shrunk to 0 (2026-11-29, docs/decisions/ADR_CALIBRATION_SHRINK.md): walk-forward OOF
    # 2019-22 at the derived line, a_hat -0.005 (se 0.111) on the analytic logit; the 95%
    # interval includes 0. Rollback: (0.1062, -0.0262).
    ("fg", "team_total"): (0.1062, -0.0262),  # owner override 2026-11-29 (rule: 0.0)
}

# Stats-only 1H/1Q moneyline probability calibrated to outcomes (2026-11-29,
# docs/decisions/ADR_MODEL_FIXES_ROUND2.md, rule segment_ml_outcome_calibration). The ML entries
# of SEGMENT_CALIBRATION reuse the spread slopes and flatten an informative probability (2023-25
# log loss 0.689 vs 0.661 raw). Slope-only Platt on the analytic logit (no MC beta), fit on
# walk-forward out-of-fold segment-ridge predictions 2017-22 and positive-part shrunk (1H a_hat
# 1.002 se 0.107; 1Q 1.044 se 0.203); adopted because 2023-25 log loss beats the spread reuse
# beyond 1.96 SE (1H -0.028 +/- 0.008, 1Q -0.012 +/- 0.004).
# Display only: it sets ``stats_outcome_calibrated_prob`` (flat rows: ``stats_home_win_prob``)
# and the value probability when no two-way price exists. With a price, the value probability
# still uses the SEGMENT_CALIBRATION market-combination slope (unchanged: no historical 1H/1Q
# prices to test a market-relative slope), and 1H/1Q edges stay withheld (GATED_SEGMENTS).
# Evidence: docs/evaluation/model_fixes_2026-11-29/segment_ml_calibration/results.json.
# Rollback: remove the entries (the stats-only probability is then the spread-reuse signal).
SEGMENT_OUTCOME_CALIBRATION: dict[tuple[str, str], float] = {
    ("1h", "moneyline"): 0.9573,
    ("1q", "moneyline"): 0.8934,
}
SEGMENT_OUTCOME_CALIBRATION_METHOD = "segment_ml_outcome_platt_oof_2017_22_shrunk_v1"

SEGMENT_CALIBRATION_METHOD = "segment_platt_logit_slope_2023_24_analytic"
# Entries re-estimated and shrunk by the pre-registered rule carry their own label.
SHRUNK_CALIBRATION_METHOD = "platt_oof_shrunk_v1_2026_11_29"
SHRUNK_CALIBRATION: frozenset[tuple[str, str]] = frozenset()  # owner override 2026-11-29

# SEGMENT_CALIBRATION slopes were fitted on the Monte Carlo P; the board prices segments
# analytically. logit(P_mc) ~= alpha + beta * logit(P_analytic) with R^2 >= 0.993 in every
# market (scripts/research/segment_calibration_transfer_20261128, results.json), so the
# fitted slope a on P_mc is a * beta on P_analytic. alpha (largest: 1Q total +0.185, the
# MC's floor-at-0 over skew) belongs to the intercept, which the market combination drops.
MC_TO_ANALYTIC_BETA: dict[tuple[str, str], float] = {
    ("1h", "spread"): 1.0207,
    ("1h", "total"): 1.0353,
    ("1h", "moneyline"): 0.9909,
    ("1h", "home_team_total"): 0.9786,
    ("1h", "away_team_total"): 1.0168,
    ("1q", "spread"): 1.1318,
    ("1q", "total"): 1.1446,
    ("1q", "moneyline"): 1.0194,
    ("1q", "home_team_total"): 0.9692,
    ("1q", "away_team_total"): 1.029,
    ("fg", "moneyline"): 0.996,
    ("fg", "home_team_total"): 0.9924,
    ("fg", "away_team_total"): 1.0127,
}

# Fire thresholds (5, 4, 3, 2) = 95th/85th/65th/40th percentiles of |calibrated P - market P|
# over 2023-25 per segment/market (5 ~ top 5%, 4 ~ top 15%). None = no model skill
# (recalibrated slope 0): fire is always 1.
# Team totals, 1H/1Q moneyline and 1Q spread/total cutoffs use real two-way no-vig
# main-book prices from the 2026 observation cache (79 games, latest quote <= 30 min
# pre-kickoff, edges vs the quoted juice); no older prices exist for these markets.
# Markets whose recalibrated slope is < LOW_SKILL_SLOPE are capped at LOW_SKILL_MAX_FIRE.
LOW_SKILL_SLOPE = 0.16
# Honest out-of-sample calibration (2026-10) found no skill in any 1H/1Q market, so their
# edges and fire ratings are withheld (shown as no-edge) unless a (segment, market) is
# added here after passing a pre-registered gate. FG is unaffected.
GATED_SEGMENTS = frozenset({"1h", "1q"})
SEGMENT_EDGE_GATE_PASSED: frozenset[tuple[str, str]] = frozenset()
NO_SKILL_REASON = "1H/1Q model has no validated skill (honest calibration); edge not shown"
LOW_SKILL_MAX_FIRE = 3
SEGMENT_FIRE_THRESHOLDS: dict[tuple[str, str], tuple[float, float, float, float] | None] = {
    ("1h", "moneyline"): (0.1905, 0.1648, 0.0954, 0.0822),
    ("1h", "spread"): (0.0507, 0.0322, 0.0198, 0.0098),
    ("1h", "team_total"): (0.0764, 0.0573, 0.0384, 0.0268),
    ("1h", "total"): (0.101, 0.0738, 0.0491, 0.0279),
    ("1q", "moneyline"): (0.1646, 0.1258, 0.0767, 0.0473),
    ("1q", "spread"): (0.1038, 0.0873, 0.0612, 0.0463),
    ("1q", "team_total"): None,
    ("1q", "total"): (0.102, 0.0732, 0.0503, 0.0366),
    ("fg", "moneyline"): (0.1622, 0.1073, 0.0676, 0.0375),
    # Owner override 2026-11-29: pre-shrink thresholds restored (rule result: slope 0, None).
    ("fg", "team_total"): (0.035, 0.0231, 0.0124, 0.0082),
}


_SEG_ENUM = {"fg": Segment.FULL_GAME, "1h": Segment.FIRST_HALF, "1q": Segment.FIRST_QUARTER}
_MARKETS = {
    "spread": Market.SPREAD,
    "total": Market.TOTAL,
    "moneyline": Market.MONEYLINE,
    "home_team_total": Market.HOME_TEAM_TOTAL,
    "away_team_total": Market.AWAY_TEAM_TOTAL,
}
SEGMENT_MARKETS: dict[str, tuple[str, ...]] = {
    "1h": ("spread", "total", "moneyline", "home_team_total", "away_team_total"),
    "1q": ("spread", "total", "moneyline", "home_team_total", "away_team_total"),
    "fg": ("moneyline", "home_team_total", "away_team_total"),
}


def _r(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(x, n)


def _implied(american: Any) -> float | None:
    if not isinstance(american, (int, float)) or american == 0:
        return None
    a = float(american)
    return 100.0 / (a + 100.0) if a > 0 else -a / (-a + 100.0)


def _simulate(game_id: str, home_pts: float, away_pts: float, seg: str) -> list[tuple[int, int]]:
    kh, ka, sh, sa, rho = SEGMENT_PARAMS[seg]
    seed = int(hashlib.sha256(f"{game_id}:{seg}".encode()).hexdigest()[:12], 16)
    rng = random.Random(seed)
    mh, ma = kh * home_pts, ka * away_pts
    c = (1 - rho * rho) ** 0.5
    out = []
    for _ in range(N_SIMS):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        h = max(0, round(mh + sh * z1))
        a = max(0, round(ma + sa * (rho * z1 + c * z2)))
        out.append((h, a))
    return out


def _cond(xs: list[float]) -> tuple[float, float]:
    """(P(x>0 | x!=0), P(x==0)) for a list of signed outcomes."""
    win = sum(1 for x in xs if x > 0)
    push = sum(1 for x in xs if x == 0)
    n = len(xs)
    return (win / (n - push) if n > push else 0.5), push / n


def _displayed_rows(
    by_line: dict[float | None, list[tuple[str, int, int]]],
    market: Market,
    cell_line: Any,
    cell_book: Any,
) -> tuple[float | None, list[tuple[str, int, int]], tuple[str, int, int]] | None:
    """(line, rows at that line, the cell book's row) for the displayed cell, if priced."""
    if not cell_book:
        return None
    if market is Market.MONEYLINE:
        key: float | None = None
    elif isinstance(cell_line, (int, float)) and not isinstance(cell_line, bool):
        key = next((k for k in by_line if k is not None and abs(k - float(cell_line)) < 1e-9), None)
        if key is None:
            return None
    else:
        return None
    rows = by_line.get(key)
    if not rows:
        return None
    row = next((r for r in rows if r[0] == cell_book), None)
    return None if row is None else (key, rows, row)


def _market(
    quotes: Sequence[OddsObservation], market: Market, home: str, away: str, cell: dict[str, Any]
) -> dict[str, Any] | None:
    """Two-way no-vig market, priced at the board's displayed line and book.

    The board cell (``cell``) is what the dashboard shows. When that cell's book has a
    complete two-sided snapshot at the cell's line, price exactly that book and line, so
    the preview's line always equals the displayed line (2026-11-22: team totals and
    1H/1Q were priced at the line most books quoted, e.g. MIN@SF away team total 20.5 at
    betmgm while the board showed pinnacle 21.5, and the dashboard rightly refused to
    attach the edge to a different line). Otherwise fall back to the line quoted by the
    most books.
    """
    sides = market_sides(market)
    snapshots = latest_two_sided_quotes(quotes, market=market, home_team_id=home, away_team_id=away)
    by_line: dict[float | None, list[tuple[str, int, int]]] = {}
    for book, snapshot in sorted(snapshots.items()):
        q, other = snapshot[sides[0]], snapshot[sides[1]]
        if q.american_price is None or other.american_price is None:
            continue
        line = None if market is Market.MONEYLINE else q.line
        by_line.setdefault(line, []).append((book, q.american_price, other.american_price))
    cell_line = cell.get("line")
    displayed = _displayed_rows(by_line, market, cell_line, cell.get("bookmaker"))
    if by_line:

        def rank(item: tuple[float | None, list[tuple[str, int, int]]]) -> tuple[int, int, float]:
            line, rows = item
            main = sum(1 for b, _, _ in rows if b in MAIN_BOOKS)
            dist = 0.0 if line is None or cell_line is None else abs(line - cell_line)
            return (main, len(rows), -dist)

        if displayed is not None:
            line, rows, cell_row = displayed
        else:
            line, rows = max(by_line.items(), key=rank)
            cell_row = None
        main_rows = [r for r in rows if r[0] in MAIN_BOOKS] or rows
        probs = []
        for _, pa, pb in main_rows:
            ia, ib = _implied(pa), _implied(pb)
            if ia is not None and ib is not None and ia + ib > 0:
                probs.append(ia / (ia + ib))
        if probs:
            books = sorted(r[0] for r in main_rows)
            pref = cell_row or next((r for r in main_rows if r[0] == "pinnacle"), main_rows[0])
            ia, ib = _implied(pref[1]), _implied(pref[2])
            pref_prob = (
                ia / (ia + ib) if ia is not None and ib is not None and ia + ib > 0 else None
            )
            return {
                "line": line,
                "price_a": pref[1],
                "price_b": pref[2],
                # Priced against the exact book and line displayed (not the cross-book median).
                "prob_a": pref_prob if pref_prob is not None else statistics.median(probs),
                "median_prob_a": statistics.median(probs),
                "bookmaker": pref[0],
                "books": books,
                "method": "two_way_no_vig_displayed_book",
                "quote_asof_utc": snapshots[pref[0]][sides[0]].provider_timestamp_utc.isoformat(),
            }
    price = cell.get("american_price")
    if _implied(price) is None or (market is not Market.MONEYLINE and cell_line is None):
        return None
    return {
        "line": None if market is Market.MONEYLINE else cell_line,
        "price_a": price,
        "price_b": None,
        "prob_a": None,
        "bookmaker": cell.get("bookmaker"),
        "books": [cell["bookmaker"]] if cell.get("bookmaker") else [],
        "method": "one_sided_quote",
        "probability_unavailable_reason": "no complete same-book same-snapshot pair",
        "quote_asof_utc": cell.get("quote_timestamp_utc"),
    }


def _sigmas(seg: str) -> dict[str, float]:
    """Residual SDs of segment margin, total and team score from SEGMENT_PARAMS."""
    _, _, sh, sa, rho = SEGMENT_PARAMS[seg]
    return {
        "margin": math.sqrt(sh * sh + sa * sa - 2 * rho * sh * sa),
        "total": math.sqrt(sh * sh + sa * sa + 2 * rho * sh * sa),
        "team": (sh + sa) / 2,
    }


def _cal_key(name: str) -> str:
    return "team_total" if name.endswith("team_total") else name


def calibrate(seg: str, name: str, p: float) -> float:
    a, b = SEGMENT_CALIBRATION.get((seg, _cal_key(name)), (1.0, 0.0))
    p = min(max(p, 1e-4), 1 - 1e-4)
    return 1 / (1 + math.exp(-(a * math.log(p / (1 - p)) + b)))


def calibrated_signal(seg: str, name: str, p: float) -> float:
    """Slope-only calibrated stats signal: sigmoid(a * logit(p_raw)).

    The fitted intercept encodes 2023-24 base rates (e.g. overs hitting less often);
    the market price already carries those, so only the slope (the model's validated
    information) is combined with the market (``board_pricing.market_anchored_prob``).
    A zero slope (no skill) returns 0.5, i.e. exactly the market probability after
    combination: no phantom edge from flattening the raw probability.

    SEGMENT_CALIBRATION was fitted on the Monte Carlo P(side | no push), while
    ``_block`` prices segments analytically (``cover_probs``). The fitted slope is
    transferred to the analytic probability with ``MC_TO_ANALYTIC_BETA`` (measured,
    R^2 >= 0.993; see scripts/research/segment_calibration_transfer_20261128). Every
    1H/1Q market stays gated (no validated skill) regardless.
    """
    a, _b = SEGMENT_CALIBRATION.get((seg, _cal_key(name)), (1.0, 0.0))
    slope = a * MC_TO_ANALYTIC_BETA.get((seg, name), 1.0)
    p = min(max(p, 1e-4), 1 - 1e-4)
    return 1 / (1 + math.exp(-(slope * math.log(p / (1 - p)))))


def outcome_calibrated_prob(seg: str, name: str, p: float) -> float | None:
    """Stats-only probability calibrated to outcomes, ``sigmoid(a * logit(p_raw))`` on the
    analytic logit (``SEGMENT_OUTCOME_CALIBRATION``); None for cells without one."""
    a = SEGMENT_OUTCOME_CALIBRATION.get((seg, name))
    if a is None:
        return None
    p = min(max(p, 1e-4), 1 - 1e-4)
    return 1 / (1 + math.exp(-(a * math.log(p / (1 - p)))))


def calibration_slope(seg: str, name: str) -> float:
    """Live slope on the analytic logit (``a * MC_TO_ANALYTIC_BETA``); 0 = no signal."""
    a, _b = SEGMENT_CALIBRATION.get((seg, _cal_key(name)), (1.0, 0.0))
    return round(a * MC_TO_ANALYTIC_BETA.get((seg, name), 1.0), 6)


def calibration_method(seg: str, name: str) -> str:
    if (seg, _cal_key(name)) in SHRUNK_CALIBRATION:
        return SHRUNK_CALIBRATION_METHOD
    return SEGMENT_CALIBRATION_METHOD


def segment_edge_gated(seg: str, name: str) -> bool:
    """True when this segment market's edges must not be presented."""
    return seg in GATED_SEGMENTS and (seg, _cal_key(name)) not in SEGMENT_EDGE_GATE_PASSED


_EDGE_FIELDS = (
    "spread_edge_pts",
    "total_edge_pts",
    "home_cover_edge_prob",
    "away_cover_edge_prob",
    "home_ml_edge_prob",
    "away_ml_edge_prob",
    "over_edge_prob",
    "under_edge_prob",
)


def segment_fire_rating(seg: str, name: str, edge: float | None) -> int:
    if segment_edge_gated(seg, name):
        return 1
    cuts = SEGMENT_FIRE_THRESHOLDS.get((seg, _cal_key(name)))
    if edge is None or cuts is None:
        return 1
    cap = 5
    if SEGMENT_CALIBRATION.get((seg, _cal_key(name)), (1.0, 0.0))[0] < LOW_SKILL_SLOPE:
        cap = LOW_SKILL_MAX_FIRE
    for cut, rating in zip(cuts, (5, 4, 3, 2), strict=True):
        if edge >= cut:
            return min(rating, cap)
    return 1


def _block(
    seg: str,
    name: str,
    sims: list[tuple[int, int]] | None,
    mkt: dict[str, Any] | None,
    pred_h: float | None,
    pred_a: float | None,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    is_tt = name in {"home_team_total", "away_team_total"}
    a_side, b_side = {
        "spread": ("home_cover", "away_cover"),
        "moneyline": ("home_ml", "away_ml"),
    }.get(name, ("over", "under"))
    line = mkt["line"] if mkt else None
    p_a: float | None = None
    push: float | None = None
    edge_pts: float | None = None
    sig = _sigmas(seg)
    if pred_h is not None and pred_a is not None and line is not None:
        if name == "spread":
            edge_pts = round(pred_h - pred_a + line, 2)
        elif name == "total":
            edge_pts = round(pred_h + pred_a - line, 2)
        elif name == "home_team_total":
            edge_pts = round(pred_h - line, 2)
        elif name == "away_team_total":
            edge_pts = round(pred_a - line, 2)
    p_raw: float | None = None
    if sims is not None and pred_h is not None and pred_a is not None:
        if name == "moneyline":
            # Segment ML comes from the segment margin: P(home leads) = N(margin, sigma).
            edge_pts = round(pred_h - pred_a, 2)
            p_raw, push = cover_probs(edge_pts, sig["margin"], 0.0)
        elif edge_pts is not None:
            key = {"spread": "margin", "total": "total"}.get(name, "team")
            p_raw, push = cover_probs(edge_pts, sig[key], line)
    m_a = mkt["prob_a"] if mkt else None
    p_stats: float | None = None
    p_outcome: float | None = None
    if p_raw is not None:
        # Fitted out-of-sample recalibration (SEGMENT_CALIBRATION slope) combined with
        # the displayed book's no-vig on the log-odds scale. The edge then has the sign
        # of the projection and is ~0 where the model has no validated skill.
        p_stats = calibrated_signal(seg, name, p_raw)
        p_outcome = outcome_calibrated_prob(seg, name, p_raw)
        # Without a two-way price the value probability is the stats-only one: the
        # outcome-calibrated probability where one is fitted (1H/1Q moneyline), not the
        # market-combination signal (no edge exists without a price).
        if m_a is None and p_outcome is not None:
            p_a = p_outcome
        else:
            p_a = market_anchored_prob(p_stats, m_a)
    outcome_only = p_outcome is not None and m_a is None
    e_a = None if p_a is None or m_a is None else p_a - m_a
    e_b = None if p_a is None or m_a is None else (1 - p_a) - (1 - m_a)
    # The shown side is the one the segment projection points to (ML: projected leader).
    proj_side = None if edge_pts is None or edge_pts == 0 else (a_side if edge_pts > 0 else b_side)
    # Only a positive edge names a best-edge side; with a 0 slope the value probability is the
    # market's and ``board_sides`` publishes the projection side (``projection_vs_line``).
    known = {
        k: v
        for k, v in ((a_side, e_a), (b_side, e_b))
        if v is not None and v > 0 and k == proj_side
    }
    slope = calibration_slope(seg, name)
    best_side = max(known, key=known.__getitem__) if known else None
    best = known.get(best_side) if best_side else None
    out: dict[str, Any] = {
        "status": "preview",
        "market": name,
        "model_id": SEGMENT_MODEL_ID if sims is not None else None,
        "predicted_home_score": _r(pred_h, 2),
        "predicted_away_score": _r(pred_a, 2),
        "predicted_margin": None if pred_h is None or pred_a is None else round(pred_h - pred_a, 2),
        "predicted_total": None if pred_h is None or pred_a is None else round(pred_h + pred_a, 2),
        "market_bookmaker": mkt["bookmaker"] if mkt else None,
        "market_books": mkt["books"] if mkt else [],
        "market_probability_method": mkt["method"] if mkt else None,
        "market_probability_unavailable_reason": (
            mkt.get("probability_unavailable_reason") if mkt else "no quoted market"
        ),
        "market_quote_asof_utc": mkt.get("quote_asof_utc") if mkt else None,
        "push_prob": _r(push),
        "best_edge_side": best_side,
        "best_edge_prob": _r(best),
        "fire_rating": fire(best),
        # Ungated bucket of the same edge. The skill/eligibility gates below
        # change only ``fire_rating``.
        "research_fire_rating": research_fire(best),
        "pick_rule": "side_from_projected_score_vs_displayed_line",
        "probs_calibrated": p_a is not None,
        "calibration_method": (
            None
            if p_a is None
            else SEGMENT_OUTCOME_CALIBRATION_METHOD
            if outcome_only
            else calibration_method(seg, name)
        ),
        "calibration_slope": slope,
        "value_signal_status": (
            "CALIBRATED" if has_market_signal(slope) else NO_SIGNAL_BEYOND_MARKET
        ),
        "raw_normal_prob_diagnostic": _r(p_raw),
        "stats_calibrated_prob": _r(p_stats),
        # Stats-only probability calibrated to outcomes (1H/1Q moneyline); display only.
        "stats_outcome_calibrated_prob": _r(p_outcome),
        "outcome_calibration_slope": SEGMENT_OUTCOME_CALIBRATION.get((seg, name)),
        "outcome_calibration_method": (
            SEGMENT_OUTCOME_CALIBRATION_METHOD if p_outcome is not None else None
        ),
        "probability_combination": (
            None
            if p_a is None
            else "stats_only_outcome_calibrated_no_two_way_price"
            if outcome_only
            else "market_logit_plus_calibrated_stats_signal"
        ),
        "staking_policy": STAKING_POLICY,
    }
    pa, pb = (mkt["price_a"], mkt["price_b"]) if mkt else (None, None)
    if name == "spread":
        out.update(
            market_home_spread=line,
            market_home_spread_price=pa,
            market_away_spread_price=pb,
            home_cover_prob=_r(p_a),
            away_cover_prob=_r(None if p_a is None else 1 - p_a),
            market_home_cover_prob=_r(m_a),
            market_away_cover_prob=_r(None if m_a is None else 1 - m_a),
            spread_edge_pts=edge_pts,
            home_cover_edge_prob=_r(e_a),
            away_cover_edge_prob=_r(e_b),
        )
    elif name == "moneyline":
        out.update(
            market_home_ml=pa,
            market_away_ml=pb,
            home_win_prob=_r(p_a),
            away_win_prob=_r(None if p_a is None else 1 - p_a),
            market_home_ml_prob=_r(m_a),
            market_away_ml_prob=_r(None if m_a is None else 1 - m_a),
            home_ml_edge_prob=_r(e_a),
            away_ml_edge_prob=_r(e_b),
        )
    else:
        if is_tt:
            team = pred_h if name == "home_team_total" else pred_a
            out["predicted_team_score"] = _r(team, 2)
        out.update(
            market_total=line,
            market_over_price=pa,
            market_under_price=pb,
            over_prob=_r(p_a),
            under_prob=_r(None if p_a is None else 1 - p_a),
            market_over_prob=_r(m_a),
            market_under_prob=_r(None if m_a is None else 1 - m_a),
            total_edge_pts=edge_pts,
            over_edge_prob=_r(e_a),
            under_edge_prob=_r(e_b),
        )
    # Gate 1H/1Q (no validated skill)
    if segment_edge_gated(seg, name):
        for key in _EDGE_FIELDS:
            if key in out:
                out[key] = None
        out.update(
            best_edge_side=None,
            best_edge_prob=None,
            fire_rating=1,
            # 1H/1Q still publish a rating of 1. Research matches that rating
            # instead of bucketing the withheld edge.
            research_fire_rating=1,
            edge_status="NO_VALIDATED_SKILL",
            edge_unavailable_reason=NO_SKILL_REASON,
        )
    elif seg == "fg":
        target = {
            "moneyline": "home_win",
            "home_team_total": "home_team_total",
            "away_team_total": "away_team_total",
        }.get(name)
        if target is not None:
            src = source or {}
            context = {
                "model_id": src.get("model_id"),
                "predicted_home_score": out.get("predicted_home_score"),
                "predicted_away_score": out.get("predicted_away_score"),
                "projection_validation_status": src.get("projection_validation_status"),
                "model_quality": src.get("model_quality"),
                "qb_integrity_status": src.get("qb_integrity_status"),
                "weather_integrity_status": src.get("weather_integrity_status"),
            }
            if not is_fire_eligible(context, segment="FG", target=target):
                out["fire_rating"] = 1
    return out


def coherent_points(ens: dict[str, Any]) -> tuple[float | None, float | None]:
    """Public home/away scores (same contract as ``board_projection.public_projection``)."""
    from gbsv_nfl.pipeline.board_projection import public_projection

    proj = public_projection(ens)
    if proj is None:
        return None, None
    return proj["home_points"], proj["away_points"]


def build_preview_segments(
    game: dict[str, Any],
    cells: list[dict[str, Any]],
    prediction: dict[str, Any] | None,
    observations: Sequence[OddsObservation],
    as_of: datetime,
    kickoff: datetime,
    segment_scores: dict[str, tuple[float, float]] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """``segment_scores`` ({"h1"|"q1": (home, away)}) are the direct stats-only 1H/1Q
    model scores; when absent a segment falls back to FG-share scaling. Either way the
    1H/1Q scores are display-only (labelled; edges stay gated)."""
    ens = (prediction or {}).get("ensemble") or {}
    hp, ap = coherent_points(ens)
    by_cell = {(c.get("segment"), c.get("market")): c for c in cells}
    gid, home, away = game.get("game_id") or "", game["home_team_id"], game["away_team_id"]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for seg, names in SEGMENT_MARKETS.items():
        seg_enum = _SEG_ENUM[seg]
        sims = None
        pred_h = pred_a = None
        if isinstance(hp, (int, float)) and isinstance(ap, (int, float)):
            kh, ka = SEGMENT_PARAMS[seg][:2]
            pred_h, pred_a = kh * hp, ka * ap
            sims = cast(list[tuple[int, int]], [])  # analytic pricing (board_pricing)
        direct = (segment_scores or {}).get(seg)
        if direct is not None:
            pred_h, pred_a = float(direct[0]), float(direct[1])
            sims = cast(list[tuple[int, int]], [])
        out[seg] = {}
        for name in names:
            market = _MARKETS[name]
            cell = by_cell.get((seg_enum.value, market.value)) or {}
            if cell.get("availability") not in (None, "AVAILABLE"):
                cell = {}
            quotes = cell_quotes(observations, gid, seg_enum, market, as_of, kickoff)
            mkt = _market(quotes, market, home, away, cell)
            block = _block(
                seg,
                name,
                sims,
                mkt,
                pred_h,
                pred_a,
                source=prediction if isinstance(prediction, dict) else None,
            )
            if seg in GATED_SEGMENTS and block.get("predicted_home_score") is not None:
                block.update(
                    model_id=SEGMENT_SCORE_MODEL_ID if direct is not None else block["model_id"],
                    score_label=SCORE_LABEL,
                    score_validation_status=VALIDATION_STATUS,
                )
            out[seg][name] = block
    return out


# --- Dashboard naming (games[i].preview.segments["1H"/"1Q"], FG team totals on preview) ---
_SPREAD_KEYS = (
    "market_home_spread",
    "market_home_spread_price",
    "market_away_spread_price",
    "home_cover_prob",
    "away_cover_prob",
    "spread_edge_pts",
    "market_home_cover_prob",
    "market_away_cover_prob",
    "home_cover_edge_prob",
    "away_cover_edge_prob",
)
_TOTAL_KEYS = (
    "market_total",
    "market_over_price",
    "market_under_price",
    "over_prob",
    "under_prob",
    "total_edge_pts",
    "market_over_prob",
    "market_under_prob",
    "over_edge_prob",
    "under_edge_prob",
)
_ML_KEYS = (
    "market_home_ml",
    "market_away_ml",
    "home_win_prob",
    "away_win_prob",
    "market_home_ml_prob",
    "market_away_ml_prob",
    "home_ml_edge_prob",
    "away_ml_edge_prob",
)


def _segment_research_fire(official: Any, *, withheld: bool, raw: int | None) -> int | None:
    """1H/1Q research fire stays at 1 while the skill gate withholds the edge.

    A segment that does not publish a rating does not gain a research rating.
    When the edge is shown, research fire is the raw ``fire()`` bucket.
    """
    if withheld:
        return None if official is None else 1
    return raw


def team_total_fields(blocks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Flatten home/away team-total blocks into ``{home,away}_team_total_*`` fields."""
    out: dict[str, Any] = {}
    for team in ("home", "away"):
        b = blocks.get(f"{team}_team_total") or {}
        p = f"{team}_team_total"
        out.update(
            {
                f"{p}_line": b.get("market_total"),
                f"{p}_over_price": b.get("market_over_price"),
                f"{p}_under_price": b.get("market_under_price"),
                f"{p}_bookmaker": b.get("market_bookmaker"),
                f"{p}_quote_asof_utc": b.get("market_quote_asof_utc"),
                f"{p}_market_probability_method": b.get("market_probability_method"),
                f"predicted_{team}_team_score": b.get("predicted_team_score"),
                f"{p}_edge_pts": b.get("total_edge_pts"),
                f"{p}_over_prob": b.get("over_prob"),
                f"{p}_under_prob": b.get("under_prob"),
                f"market_{p}_over_prob": b.get("market_over_prob"),
                f"market_{p}_under_prob": b.get("market_under_prob"),
                f"{p}_over_edge_prob": b.get("over_edge_prob"),
                f"{p}_under_edge_prob": b.get("under_edge_prob"),
                f"{p}_best_edge_side": b.get("best_edge_side"),
                f"{p}_calibration_method": b.get("calibration_method"),
                f"{p}_calibration_slope": b.get("calibration_slope"),
                f"{p}_value_signal_status": b.get("value_signal_status"),
                f"{p}_fire_rating": b.get("fire_rating", 1),
                f"research_{p}_fire_rating": b.get("research_fire_rating"),
            }
        )
    return out


def flat_segment_preview(blocks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """One flat row per segment with the same field names as the FG preview."""
    sp, tot, ml = (
        blocks.get("spread") or {},
        blocks.get("total") or {},
        blocks.get("moneyline") or {},
    )
    base = next((b for b in (sp, tot, ml) if b.get("model_id")), sp or tot or ml)
    row: dict[str, Any] = {
        "status": "preview",
        "model_id": base.get("model_id"),
        "score_label": base.get("score_label"),
        "score_validation_status": base.get("score_validation_status"),
        "predicted_home_score": base.get("predicted_home_score"),
        "predicted_away_score": base.get("predicted_away_score"),
        "predicted_margin": base.get("predicted_margin"),
        "predicted_total": base.get("predicted_total"),
        "market_bookmaker": sp.get("market_bookmaker") or tot.get("market_bookmaker"),
        "market_spread_bookmaker": sp.get("market_bookmaker"),
        "market_total_bookmaker": tot.get("market_bookmaker"),
        "market_ml_bookmaker": ml.get("market_bookmaker"),
        "market_spread_quote_asof_utc": sp.get("market_quote_asof_utc"),
        "market_total_quote_asof_utc": tot.get("market_quote_asof_utc"),
        "market_ml_quote_asof_utc": ml.get("market_quote_asof_utc"),
        "spread_market_probability_method": sp.get("market_probability_method"),
        "total_market_probability_method": tot.get("market_probability_method"),
        "ml_market_probability_method": ml.get("market_probability_method"),
    }
    row.update({k: sp.get(k) for k in _SPREAD_KEYS})
    row.update({k: tot.get(k) for k in _TOTAL_KEYS})
    row.update({k: ml.get(k) for k in _ML_KEYS})
    # Stats-only win probability calibrated to outcomes (ADR_MODEL_FIXES_ROUND2); a display
    # number, never an edge (``home_win_prob`` stays the value probability).
    stats_home = ml.get("stats_outcome_calibrated_prob")
    row.update(
        stats_home_win_prob=stats_home,
        stats_away_win_prob=None if stats_home is None else _r(1 - stats_home),
        stats_win_prob_method=ml.get("outcome_calibration_method"),
        stats_win_prob_calibration_slope=ml.get("outcome_calibration_slope"),
    )
    shown = {sp.get("best_edge_side"), tot.get("best_edge_side")}
    edges = {
        k: row[f"{k}_edge_prob"]
        for k in ("home_cover", "away_cover", "over", "under")
        if k in shown and row.get(f"{k}_edge_prob") is not None
    }
    best_side = max(edges, key=edges.__getitem__) if edges else None
    best = edges.get(best_side) if best_side else None
    headline_fire = fire(best)
    ml_fire = ml.get("fire_rating", 1)
    row.update(
        best_edge_side=best_side,
        best_edge_prob=best,
        fire_rating=headline_fire,
        research_fire_rating=_segment_research_fire(
            headline_fire,
            withheld=best is None
            and (
                sp.get("edge_status") == "NO_VALIDATED_SKILL"
                or tot.get("edge_status") == "NO_VALIDATED_SKILL"
            ),
            raw=research_fire(best),
        ),
        probs_calibrated=any(b.get("probs_calibrated") for b in (sp, tot, ml)),
        calibration_method=SEGMENT_CALIBRATION_METHOD
        if any(b.get("probs_calibrated") for b in (sp, tot, ml))
        else None,
        moneyline_fire_rating=ml_fire,
        research_moneyline_fire_rating=_segment_research_fire(
            ml_fire,
            withheld=ml.get("edge_status") == "NO_VALIDATED_SKILL",
            raw=ml.get("research_fire_rating"),
        ),
        moneyline_best_edge_side=ml.get("best_edge_side"),
    )
    row.update(team_total_fields(blocks))
    gated = [b.get("edge_unavailable_reason") for b in (sp, tot, ml) if b.get("edge_status")]
    if gated:
        row.update(edge_status="NO_VALIDATED_SKILL", edge_unavailable_reason=gated[0])
    row["staking_policy"] = STAKING_POLICY
    return row


def attach_dashboard_preview(preview: dict[str, Any], segments: dict[str, Any]) -> None:
    """Mutate ``preview``: FG team totals + FG away ML inline, ``segments`` {"1H","1Q"}."""
    fg = segments.get("fg") or {}
    preview.update(team_total_fields(fg))
    fml = fg.get("moneyline") or {}

    # If preview already has FG ML market_home_ml_prob (from board_preview.py's ml_cell),
    # then market_home_ml and market_away_ml are ALREADY set from the same quote pair.
    # Computing market_away_ml_prob as 1 - market_home_ml_prob ensures complementarity.
    # Do NOT mix away price/prob from segment, which may be from a different snapshot/book.
    has_preview_ml = preview.get("market_home_ml_prob") is not None

    if has_preview_ml:
        # Preview has the FG ML cell: use its complementary away prob, don't touch prices.
        home_prob = float(preview["market_home_ml_prob"])
        preview["market_away_ml_prob"] = _r(1.0 - home_prob)
    else:
        # Preview has no FG ML cell: use segment's values (already internally complementary).
        for k in ("market_away_ml", "market_away_ml_prob"):
            preview.setdefault(k, fml.get(k))

    # Win probs and edges use the unified home_win_prob, safe to default from segment.
    for k in ("away_win_prob", "away_ml_edge_prob"):
        preview.setdefault(k, fml.get(k))

    align_fg_win_probs(preview)
    preview["segments"] = {
        "1H": flat_segment_preview(segments.get("1h") or {}),
        "1Q": flat_segment_preview(segments.get("1q") or {}),
    }


def align_fg_win_probs(preview: dict[str, Any]) -> None:
    """One FG win probability: the Normal public-margin ``home_win_prob``.

    Away win prob is its complement and both moneyline edges derive from it, so the
    board and pick card can never show different FG win numbers.

    Since 2026-11-29 (docs/decisions/ADR_MODEL_FIXES_ROUND2.md) the edges compare the
    market-relative value probability ``value_home_win_prob`` =
    ``market_relative_prob(home_win_prob, market, CAL_MONEYLINE_MARKET a)`` with the no-vig
    price. Its slope is 0 (no signal beyond the close), so the value probability is the
    market's, both edges are 0, fire is 1 and no best-edge side is named (``board_sides``
    publishes the projection side). ``home_win_prob`` itself stays the stats-only number.
    """
    hwp = preview.get("home_win_prob")
    if isinstance(hwp, bool) or not isinstance(hwp, (int, float)):
        return
    hwp = float(hwp)
    preview["away_win_prob"] = _r(1 - hwp)
    m_home = preview.get("market_home_ml_prob")
    m_home = (
        None if isinstance(m_home, bool) or not isinstance(m_home, (int, float)) else float(m_home)
    )
    m_away = preview.get("market_away_ml_prob")
    m_away = (
        None if isinstance(m_away, bool) or not isinstance(m_away, (int, float)) else float(m_away)
    )
    if m_away is None and m_home is not None:
        m_away = 1 - m_home
        preview["market_away_ml_prob"] = _r(m_away)
    slope = fg_moneyline_slope()
    value = market_relative_prob(hwp, m_home, slope)
    preview["value_home_win_prob"] = _r(value)
    preview["value_away_win_prob"] = _r(None if value is None else 1 - value)
    preview["moneyline_calibration_slope"] = slope
    preview["moneyline_calibration_method"] = FG_ML_CALIBRATION_METHOD
    status = preview.get("value_signal_status")
    if isinstance(status, dict):
        status["moneyline"] = "CALIBRATED" if has_market_signal(slope) else NO_SIGNAL_BEYOND_MARKET
    preview["home_ml_edge_prob"] = _r(None if value is None or m_home is None else value - m_home)
    preview["away_ml_edge_prob"] = _r(
        None if value is None or m_away is None else (1 - value) - m_away
    )
    # FG moneyline pick/fire from the same value probability (the 1H/1Q segment rows already
    # carry these; the dashboard reads them for the FG moneyline cell). Only a positive edge
    # on the projected winner names a side (as 1H/1Q): a pick never contradicts the score.
    projected_winner = "home_ml" if hwp > 0.5 else "away_ml" if hwp < 0.5 else None
    ml_edges = {
        side: e
        for side, e in (
            ("home_ml", preview["home_ml_edge_prob"]),
            ("away_ml", preview["away_ml_edge_prob"]),
        )
        if e is not None and e > 0 and side == projected_winner
    }
    ml_best = max(ml_edges, key=ml_edges.__getitem__) if ml_edges else None
    preview["moneyline_best_edge_side"] = ml_best
    # Audit: a positive value edge on the projected loser is published, never picked.
    loser_edges = [
        side
        for side, e in (
            ("home_ml", preview["home_ml_edge_prob"]),
            ("away_ml", preview["away_ml_edge_prob"]),
        )
        if e is not None and e > 0 and side != projected_winner
    ]
    preview["moneyline_best_edge_side_overridden_edge_side"] = (
        loser_edges[0] if loser_edges else None
    )
    ml_edge = ml_edges[ml_best] if ml_best else None
    ml_fire = fire(ml_edge)
    # Research fire is the pre-gate bucket. Eligibility changes only the official rating.
    preview["research_moneyline_fire_rating"] = research_fire(ml_edge)
    if not is_fire_eligible(preview, segment="FG", target="home_win"):
        ml_fire = 1
    preview["moneyline_fire_rating"] = ml_fire
