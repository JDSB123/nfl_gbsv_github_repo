"""Partial, reproducible refit of ``board_preview_segments.SEGMENT_CALIBRATION``.

Committed protocol (comments in ``board_preview_segments``): Platt recalibration of the raw Monte
Carlo ``P(side | no push)``, ``p = sigmoid(a * logit(p_raw) + b)``, fit per segment/market on
2023-24 with the slope clamped >= 0, judged on a 2025 holdout. Event definitions:

* 1H/1Q spread and total: closing two-way no-vig main-book 1H/1Q lines.
* FG moneyline: games with nflverse closing moneylines; event = home win (ties excluded).
* Team totals (pooled home and away, one (a, b) per segment): a synthetic line = the nearest
  .5 (``floor(x) + 0.5``) to the FG-close-implied team score x the segment share, the implied
  home score being (total_line + spread_line) / 2 (nflverse ``spread_line`` is the home margin).
* 1H/1Q moneyline: reuse the segment spread coefficients.

What this module can fit from repo/nflverse inputs: FG moneyline and the 1H/1Q/FG team totals
(nflverse ``games.csv`` carries FG closing spread, total and moneylines). It cannot fit 1H/1Q
spread/total, and therefore not 1H/1Q moneyline either, because no historical 1H/1Q closing
lines exist in the repo or in nflverse (``MISSING_INPUTS``). Nothing is substituted for them.

The raw probabilities are the production Monte Carlo (``board_preview_segments._simulate`` /
``_cond`` with the committed SEGMENT_PARAMS, 10,000 seeded draws) on the point-in-time FG
projection replayed by ``backtest_joint.py``. Closing lines only define events; they are never
model inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models.refit_common import brier, fit_logistic, log_loss, logit, sigmoid
from gbsv_nfl.pipeline import board_preview_segments as bps

FITTABLE: tuple[tuple[str, str], ...] = (
    ("fg", "moneyline"),
    ("fg", "team_total"),
    ("1h", "team_total"),
    ("1q", "team_total"),
)
MISSING_INPUTS: dict[tuple[str, str], str] = {
    (seg, market): (
        f"historical closing two-way no-vig main-book {seg.upper()} {market} lines "
        "(line + both prices, same book and snapshot) for 2023-2025; nflverse games.csv has FG "
        "closes only and the repo's odds cache holds 2026 observations only"
    )
    for seg in ("1h", "1q")
    for market in ("spread", "total")
} | {
    (seg, "moneyline"): (
        f"committed protocol reuses the {seg.upper()} spread coefficients, which need the "
        f"missing {seg.upper()} spread closes"
    )
    for seg in ("1h", "1q")
}
SEG_COL = {"fg": "fg", "1h": "h1", "1q": "q1"}


@dataclass(frozen=True)
class CalibrationConfig:
    fit_seasons: tuple[int, ...] = (2023, 2024)
    holdout_seasons: tuple[int, ...] = (2025,)

    def __post_init__(self) -> None:
        if max(self.fit_seasons) >= min(self.holdout_seasons):
            raise ValueError("holdout seasons must come after every fit season")


def half_line(x: float) -> float:
    """Nearest .5 line (k + 0.5) to ``x``."""
    return math.floor(x) + 0.5


def raw_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    """Long table of (game, segment, market, side) raw MC probabilities and outcomes.

    ``frame`` needs game_id, season, pred_home, pred_away, the segment outcome columns, and the
    nflverse closes spread_line, total_line, home_moneyline, away_moneyline.
    """
    recs: list[dict[str, Any]] = []
    for g in frame.itertuples(index=False):
        has_ml = not (pd.isna(g.home_moneyline) or pd.isna(g.away_moneyline))
        has_lines = not (pd.isna(g.spread_line) or pd.isna(g.total_line))
        implied = (
            ((g.total_line + g.spread_line) / 2, (g.total_line - g.spread_line) / 2)
            if has_lines
            else None
        )
        for seg, col in SEG_COL.items():
            sims = bps._simulate(str(g.game_id), float(g.pred_home), float(g.pred_away), seg)
            yh, ya = float(getattr(g, f"{col}_h")), float(getattr(g, f"{col}_a"))
            base = {"game_id": g.game_id, "season": int(g.season), "segment": seg}
            if (has_ml or seg != "fg") and yh != ya:
                p, _ = bps._cond([h - a for h, a in sims])
                recs.append(
                    base
                    | {"market": "moneyline", "side": "home", "p_raw": p, "won": float(yh > ya)}
                )
            if implied is not None:
                kh, ka = bps.SEGMENT_PARAMS[seg][:2]
                for side, share, imp, y, i in (
                    ("home", kh, implied[0], yh, 0),
                    ("away", ka, implied[1], ya, 1),
                ):
                    line = half_line(share * imp)
                    p, _ = bps._cond([s[i] - line for s in sims])
                    recs.append(
                        base
                        | {
                            "market": "team_total",
                            "side": side,
                            "line": line,
                            "p_raw": p,
                            "won": float(y > line),
                        }
                    )
    return pd.DataFrame.from_records(recs)


def _scores(
    p_raw: np.ndarray[Any, Any], won: np.ndarray[Any, Any], fits: Mapping[str, tuple[float, float]]
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(won),
        "base_rate": round(float(np.mean(won)), 4),
        "mean_p_raw": round(float(np.mean(p_raw)), 4),
        "log_loss_coin": round(math.log(2), 4),
        "log_loss_raw": round(log_loss(p_raw, won), 5),
        "brier_raw": round(brier(p_raw, won), 5),
    }
    for name, (a, b) in fits.items():
        p = sigmoid(a * logit(p_raw) + b)
        out[f"log_loss_{name}"] = round(log_loss(p, won), 5)
        out[f"brier_{name}"] = round(brier(p, won), 5)
    return out


def refit(raw: pd.DataFrame, config: CalibrationConfig | None = None) -> dict[str, Any]:
    """Fit (a, b) on the fit seasons per fittable cell; score fit and holdout seasons."""
    config = config or CalibrationConfig()
    cells: dict[str, Any] = {}
    coefficients: dict[str, list[float]] = {}
    targets = [(cell, "committed_protocol") for cell in FITTABLE] + [
        (("1h", "moneyline"), "diagnostic_direct_outcome"),
        (("1q", "moneyline"), "diagnostic_direct_outcome"),
    ]
    for (seg, market), kind in targets:
        rows = raw[(raw["segment"] == seg) & (raw["market"] == market)]
        fit_rows = rows[rows["season"].isin(config.fit_seasons)]
        hold = rows[rows["season"].isin(config.holdout_seasons)]
        if fit_rows.empty or hold.empty:
            raise ValueError(f"{seg} {market}: no fit or holdout rows")
        a, b = fit_logistic(logit(fit_rows["p_raw"]), fit_rows["won"], min_slope=0.0)
        key = f"{seg}|{market}"
        committed = bps.SEGMENT_CALIBRATION[(seg, market)]
        fits = {"refit_cal": (a, b), "committed_cal": committed}
        cells[key] = {
            "kind": kind,
            "refit": [round(a, 4), round(b, 4)],
            "committed": list(committed),
            "fit_seasons": _scores(fit_rows["p_raw"].to_numpy(), fit_rows["won"].to_numpy(), fits),
            "holdout": _scores(hold["p_raw"].to_numpy(), hold["won"].to_numpy(), fits),
        }
        if kind == "committed_protocol":
            coefficients[key] = [round(a, 4), round(b, 4)]
    return {
        "coefficients": coefficients,
        "cells": cells,
        "not_fit": {f"{s}|{m}": why for (s, m), why in MISSING_INPUTS.items()},
    }
