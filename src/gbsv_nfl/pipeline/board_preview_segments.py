"""Additive per-segment preview blocks (``games[].preview_segments``).

Shape::

    preview_segments = {
        "1h": {"spread", "total", "moneyline", "home_team_total", "away_team_total"},
        "1q": {...same five...},
        "fg": {"moneyline", "home_team_total", "away_team_total"},
    }

FG spread/total stay in ``games[].preview`` (board_preview.py); this module never
touches that block. Field names reuse the FG preview names.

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
across books at the line quoted by the most books. If no book has both sides,
the board cell's single price is used with a half-overround haircut
(``market_probability_method="single_side_approx"``). Null where no market.

Staking: always ``PASS_GATE_NOT_MET``. Fire rating reuses board_preview.fire_rating.
"""

from __future__ import annotations

import hashlib
import random
import statistics
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.sharp_square import cell_quotes
from gbsv_nfl.pipeline.board_preview import fire_rating
from gbsv_nfl.pricing.sides import classify_quote_side

MAIN_BOOKS: tuple[str, ...] = ("pinnacle", "draftkings", "fanduel", "betmgm", "williamhill_us")
STAKING_POLICY = "PASS_GATE_NOT_MET"
SEGMENT_MODEL_ID = "stats_segment_mc_v1"
N_SIMS = 10_000
SINGLE_SIDE_OVERROUND = 0.025
# segment: (home share of FG pred, away share, home resid sd, away resid sd, rho)
SEGMENT_PARAMS: dict[str, tuple[float, float, float, float, float]] = {
    "fg": (1.0185, 0.9929, 9.466, 9.285, 0.051),
    "1h": (0.5244, 0.4866, 6.901, 6.727, -0.149),
    "1q": (0.2052, 0.1861, 4.450, 4.221, -0.164),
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


def _market(
    quotes: Sequence[OddsObservation], market: Market, home: str, away: str, cell: dict[str, Any]
) -> dict[str, Any] | None:
    """Two-way no-vig market at the line quoted by the most books."""
    sides = ("home", "away") if market in {Market.SPREAD, Market.MONEYLINE} else ("over", "under")
    latest: dict[tuple[str, str], OddsObservation] = {}
    for q in quotes:
        side = classify_quote_side(q, home_team_id=home, away_team_id=away)
        if side not in sides or q.american_price is None:
            continue
        key = (q.bookmaker, str(side))
        if key not in latest or q.provider_timestamp_utc > latest[key].provider_timestamp_utc:
            latest[key] = q
    by_line: dict[float | None, list[tuple[str, int, int]]] = {}
    for (book, side_key), q in latest.items():
        if side_key != sides[0] or q.american_price is None:
            continue
        other = latest.get((book, sides[1]))
        if other is None or other.american_price is None:
            continue
        if market is Market.SPREAD:
            if q.line is None or other.line is None or abs(q.line + other.line) > 1e-9:
                continue
        elif market is not Market.MONEYLINE and (q.line is None or other.line != q.line):
            continue
        line = None if market is Market.MONEYLINE else q.line
        by_line.setdefault(line, []).append((book, q.american_price, other.american_price))
    cell_line = cell.get("line")
    if by_line:

        def rank(item: tuple[float | None, list[tuple[str, int, int]]]) -> tuple[int, int, float]:
            line, rows = item
            main = sum(1 for b, _, _ in rows if b in MAIN_BOOKS)
            dist = 0.0 if line is None or cell_line is None else abs(line - cell_line)
            return (main, len(rows), -dist)

        line, rows = max(by_line.items(), key=rank)
        main_rows = [r for r in rows if r[0] in MAIN_BOOKS] or rows
        probs = []
        for _, pa, pb in main_rows:
            ia, ib = _implied(pa), _implied(pb)
            if ia is not None and ib is not None and ia + ib > 0:
                probs.append(ia / (ia + ib))
        if probs:
            books = sorted(r[0] for r in main_rows)
            pref = next((r for r in main_rows if r[0] == "pinnacle"), main_rows[0])
            return {
                "line": line,
                "price_a": pref[1],
                "price_b": pref[2],
                "prob_a": statistics.median(probs),
                "bookmaker": pref[0],
                "books": books,
                "method": "two_way_no_vig_median_main_books"
                if any(b in MAIN_BOOKS for b in books)
                else "two_way_no_vig_median_other_books",
            }
    price = cell.get("american_price")
    imp = _implied(price)
    if imp is None or (market is not Market.MONEYLINE and cell_line is None):
        return None
    return {
        "line": None if market is Market.MONEYLINE else cell_line,
        "price_a": price,
        "price_b": None,
        "prob_a": min(max(imp - SINGLE_SIDE_OVERROUND / 2, 0.0), 1.0),
        "bookmaker": cell.get("bookmaker"),
        "books": [cell.get("bookmaker")] if cell.get("bookmaker") else [],
        "method": "single_side_approx",
    }


def _block(
    name: str,
    sims: list[tuple[int, int]] | None,
    mkt: dict[str, Any] | None,
    pred_h: float | None,
    pred_a: float | None,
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
    if sims is not None and (mkt is not None or name == "moneyline"):
        if name == "spread" and line is not None:
            p_a, push = _cond([h - a + line for h, a in sims])
        elif name == "moneyline":
            p_a, push = _cond([h - a for h, a in sims])
        elif line is not None:
            idx = {"home_team_total": (0,), "away_team_total": (1,)}.get(name, (0, 1))
            p_a, push = _cond([sum(s[i] for i in idx) - line for s in sims])
    if pred_h is not None and pred_a is not None and line is not None:
        if name == "spread":
            edge_pts = round(pred_h - pred_a + line, 2)
        elif name == "total":
            edge_pts = round(pred_h + pred_a - line, 2)
        elif name == "home_team_total":
            edge_pts = round(pred_h - line, 2)
        elif name == "away_team_total":
            edge_pts = round(pred_a - line, 2)
    m_a = mkt["prob_a"] if mkt else None
    e_a = None if p_a is None or m_a is None else p_a - m_a
    e_b = None if p_a is None or m_a is None else (1 - p_a) - (1 - m_a)
    known = {k: v for k, v in ((a_side, e_a), (b_side, e_b)) if v is not None}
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
        "push_prob": _r(push),
        "best_edge_side": best_side,
        "best_edge_prob": _r(best),
        "fire_rating": fire_rating(best),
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
    return out


def build_preview_segments(
    game: dict[str, Any],
    cells: list[dict[str, Any]],
    prediction: dict[str, Any] | None,
    observations: Sequence[OddsObservation],
    as_of: datetime,
    kickoff: datetime,
) -> dict[str, dict[str, dict[str, Any]]]:
    ens = (prediction or {}).get("ensemble") or {}
    hp, ap = ens.get("home_points"), ens.get("away_points")
    if (hp is None or ap is None) and ens.get("home_margin") is not None and ens.get("total"):
        hp = (ens["total"] + ens["home_margin"]) / 2
        ap = (ens["total"] - ens["home_margin"]) / 2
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
            sims = _simulate(gid, hp, ap, seg)
        out[seg] = {}
        for name in names:
            market = _MARKETS[name]
            cell = by_cell.get((seg_enum.value, market.value)) or {}
            if cell.get("availability") not in (None, "AVAILABLE"):
                cell = {}
            quotes = cell_quotes(observations, gid, seg_enum, market, as_of, kickoff)
            mkt = _market(quotes, market, home, away, cell)
            out[seg][name] = _block(name, sims, mkt, pred_h, pred_a)
    return out
