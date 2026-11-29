"""Pre-registered shrinkage of calibration slopes toward 0 (no information beyond the market).

Rule (docs/decisions/ADR_CALIBRATION_SHRINK.md), fixed before the 2023-25 test was scored:

* ``a_hat``: slope-only Platt MLE ``P(won) = sigmoid(a * x)`` on walk-forward out-of-fold rows
  of the training seasons (``joint_refit.refit``): ``x = edge / sd`` for FG cover/over,
  ``x = logit(Normal(pred - line, sigma_team))`` for FG team totals at the derived line.
* ``se = max(se_fisher, se_cluster)``: observed-information SE and a sandwich SE clustered by
  (season, week), with the ``G / (G - 1)`` factor.
* ``a* = max(0, a_hat) * max(0, 1 - (Z_CRIT * se / a_hat) ** 2)``: 0 whenever the 95% interval
  includes 0 or the slope is negative; continuous above that.

The test seasons never enter the estimate. ``score_*`` helpers evaluate committed vs shrunk
slopes on the test seasons once, for the report.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models import joint_refit
from gbsv_nfl.pipeline.board_pricing import fire, market_anchored_prob

RULE_ID = "positive_part_shrink_z1.96_oof_v1"
# Slopes production served before this rule (rollback values; the script scores them).
PRE_SHRINK_SLOPES: dict[str, float] = {
    "fg_cover": 0.31386,  # stats_joint_coefs.CAL_COVER["a"]
    "fg_over": 0.03268,  # stats_joint_coefs.CAL_OVER["a"]
    "fg_team_total_mc": 0.1062,  # SEGMENT_CALIBRATION[("fg", "team_total")][0]
}
Z_CRIT = 1.959963984540054  # two-sided 95%
# The card's tracking-lean threshold (``evaluation.picks.MIN_TRACKING_EDGE``).
LEAN_EDGE = 0.03
FIRE_EDGE = 0.02  # ``board_pricing.fire`` >= 2
P_CLIP = 1e-4  # ``board_preview_segments.calibrated_signal`` clamp


@dataclass(frozen=True)
class SlopeEstimate:
    market: str
    n: int
    n_clusters: int
    a_hat: float
    se_fisher: float
    se_cluster: float
    se: float
    z: float
    ci95: tuple[float, float]
    a_shrunk: float

    def as_dict(self, digits: int = 5) -> dict[str, Any]:
        out = asdict(self)
        for key in ("a_hat", "se_fisher", "se_cluster", "se", "z", "a_shrunk"):
            out[key] = round(float(out[key]), digits)
        out["ci95"] = [round(float(v), digits) for v in self.ci95]
        return out


def shrink_slope(a_hat: float, se: float, z: float = Z_CRIT) -> float:
    """Positive-part shrinkage: 0 unless ``a_hat > 0`` and ``a_hat / se > z``."""
    if not math.isfinite(a_hat) or not math.isfinite(se) or se < 0:
        raise ValueError("slope and standard error must be finite, se >= 0")
    if a_hat <= 0:
        return 0.0
    factor = 1.0 - (z * se / a_hat) ** 2
    return a_hat * factor if factor > 0 else 0.0


def slope_standard_errors(
    x: np.ndarray[Any, Any], won: np.ndarray[Any, Any], a: float, clusters: Sequence[Hashable]
) -> tuple[float, float, int]:
    """(Fisher SE, cluster-robust sandwich SE, number of clusters) of the slope at ``a``."""
    xs = np.asarray(x, dtype=float)
    y = np.asarray(won, dtype=float)
    if len(xs) != len(y) or len(xs) != len(clusters):
        raise ValueError("x, won and clusters must have the same length")
    p = 1.0 / (1.0 + np.exp(-a * xs))
    info = float(np.sum(p * (1.0 - p) * xs * xs))
    if info <= 0:
        raise ValueError("no information about the slope (all x are 0)")
    score = (y - p) * xs
    by_cluster = pd.Series(score).groupby(pd.Series(list(clusters))).sum().to_numpy(dtype=float)
    g = len(by_cluster)
    if g < 2:
        raise ValueError("need at least two clusters")
    meat = float(np.sum(by_cluster**2)) * g / (g - 1)
    return 1.0 / math.sqrt(info), math.sqrt(meat) / info, g


def estimate(sample: pd.DataFrame, market: str, z: float = Z_CRIT) -> SlopeEstimate:
    """Apply the rule to a sample with columns ``x``, ``won``, ``season``, ``week``."""
    x = sample["x"].to_numpy(dtype=float)
    won = sample["won"].to_numpy(dtype=float)
    a_hat = joint_refit.fit_platt_slope(x, won, 1.0)
    clusters = list(zip(sample["season"].astype(int), sample["week"].astype(int), strict=True))
    se_f, se_c, g = slope_standard_errors(x, won, a_hat, clusters)
    se = max(se_f, se_c)
    return SlopeEstimate(
        market=market,
        n=len(sample),
        n_clusters=g,
        a_hat=a_hat,
        se_fisher=se_f,
        se_cluster=se_c,
        se=se,
        z=a_hat / se,
        ci95=(a_hat - Z_CRIT * se, a_hat + Z_CRIT * se),
        a_shrunk=shrink_slope(a_hat, se, z),
    )


# --- out-of-fold samples (training seasons only) -------------------------------------------


def _frame(rows: pd.DataFrame, x: np.ndarray[Any, Any], won: np.ndarray[Any, Any]) -> Any:
    return pd.DataFrame(
        {
            "game_id": rows["game_id"].to_numpy(),
            "season": rows["season"].to_numpy(dtype=int),
            "week": rows["week"].to_numpy(dtype=int),
            "x": x,
            "won": won,
        }
    )


def oof_cover_sample(result: joint_refit.RefitResult) -> pd.DataFrame:
    """Nested walk-forward cover rows (same rows and edges as ``refit``'s cover slope)."""
    rows = result.oof[result.oof["cal_stacked"].notna()]
    margin = joint_refit._served_margin(rows, rows["cal_stacked"].to_numpy())
    return _side_sample(rows, margin, "spread_line", "result", result.config.cover_sd)


def oof_over_sample(result: joint_refit.RefitResult) -> pd.DataFrame:
    rows = result.oof
    total = joint_refit._served_total(rows, rows["oof_total"].to_numpy())
    return _side_sample(rows, total, "total_line", "total", result.config.over_sd)


def _side_sample(
    rows: pd.DataFrame, proj: np.ndarray[Any, Any], line: str, actual: str, sd: float
) -> pd.DataFrame:
    edge = np.asarray(proj, dtype=float) - rows[line].to_numpy(dtype=float)
    diff = (rows[actual] - rows[line]).to_numpy(dtype=float)
    keep = (diff != 0) & ~np.isnan(diff) & ~np.isnan(edge)
    out: pd.DataFrame = _frame(rows[keep], edge[keep] / sd, (diff[keep] > 0).astype(float))
    return out


def derived_team_lines(frame: pd.DataFrame) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """(home, away) derived team-total lines: the x.5 nearest the close-implied team score.

    nflverse ``spread_line`` is home minus away (positive = home favoured). A benchmark only,
    never a sportsbook quote.
    """
    total = frame["total_line"].to_numpy(dtype=float)
    spread = frame["spread_line"].to_numpy(dtype=float)
    home = (total + spread) / 2.0
    away = (total - spread) / 2.0
    return np.floor(home) + 0.5, np.floor(away) + 0.5


def team_total_x(
    pred: np.ndarray[Any, Any], line: np.ndarray[Any, Any], sigma: float
) -> np.ndarray[Any, Any]:
    """``logit(Normal(pred - line, sigma))`` with the board's clamp."""
    dist = NormalDist()
    p = np.array([dist.cdf(float(v) / sigma) for v in np.asarray(pred - line, dtype=float)])
    p = np.clip(p, P_CLIP, 1 - P_CLIP)
    out: np.ndarray[Any, Any] = np.log(p / (1 - p))
    return out


def team_total_sample(
    rows: pd.DataFrame,
    margin: np.ndarray[Any, Any],
    total: np.ndarray[Any, Any],
    sigma: float,
) -> pd.DataFrame:
    """Home and away team-total rows (two per game) at the derived lines; pushes impossible."""
    home_pred = (np.asarray(total, dtype=float) + np.asarray(margin, dtype=float)) / 2.0
    away_pred = (np.asarray(total, dtype=float) - np.asarray(margin, dtype=float)) / 2.0
    home_line, away_line = derived_team_lines(rows)
    parts = []
    for side, pred, line, score in (
        ("home", home_pred, home_line, "home_score"),
        ("away", away_pred, away_line, "away_score"),
    ):
        actual = rows[score].to_numpy(dtype=float)
        keep = ~np.isnan(line) & ~np.isnan(actual) & ~np.isnan(pred)
        part = _frame(
            rows[keep],
            team_total_x(pred[keep], line[keep], sigma),
            (actual[keep] > line[keep]).astype(float),
        )
        part["side"] = side
        part["line"] = line[keep]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def oof_team_total_sample(result: joint_refit.RefitResult, sigma: float) -> pd.DataFrame:
    rows = result.oof[result.oof["cal_stacked"].notna()]
    margin = joint_refit._served_margin(rows, rows["cal_stacked"].to_numpy())
    total = joint_refit._served_total(rows, rows["oof_total"].to_numpy())
    return team_total_sample(rows, margin, total, sigma)


# --- one-time test scoring --------------------------------------------------------------------


def american_breakeven(price: float) -> float:
    return 100.0 / (price + 100.0) if price > 0 else -price / (-price + 100.0)


def american_profit(price: float) -> float:
    """Profit per unit staked on a win at an American price."""
    return price / 100.0 if price > 0 else 100.0 / -price


def no_vig(price_a: Any, price_b: Any) -> float | None:
    try:
        a, b = float(price_a), float(price_b)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(a) and math.isfinite(b)) or abs(a) < 100 or abs(b) < 100:
        return None
    pa, pb = american_breakeven(a), american_breakeven(b)
    return pa / (pa + pb)


def _log_loss(p: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    return joint_refit.log_loss(p, y)


def _brier(p: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def score_side_market(
    test: pd.DataFrame,
    proj: np.ndarray[Any, Any],
    *,
    line: str,
    actual: str,
    price_a: str,
    price_b: str,
    sd: float,
    slopes: dict[str, float],
) -> dict[str, Any]:
    """Score FG cover (side A = home) or over (side A = over) on the test seasons.

    Per slope: stats-only ``sigmoid(a * edge / sd)`` vs a coin; the market-anchored value
    probability (``board_pricing.market_anchored_prob``) vs the close's two-way no-vig; and the
    games the board would rate fire >= 2 or a lean, with their hit rate and flat-stake return
    at the closing price of the side the projection picks. Pushes excluded.
    """
    edge = np.asarray(proj, dtype=float) - test[line].to_numpy(dtype=float)
    diff = (test[actual] - test[line]).to_numpy(dtype=float)
    keep = (diff != 0) & ~np.isnan(diff) & ~np.isnan(edge)
    edge, won = edge[keep], (diff[keep] > 0).astype(float)
    pa = test[price_a].to_numpy()[keep]
    pb = test[price_b].to_numpy()[keep]
    market = np.array(
        [np.nan if (m := no_vig(a, b)) is None else m for a, b in zip(pa, pb, strict=True)]
    )
    priced = ~np.isnan(market)
    side_a = edge > 0
    signed = edge != 0
    out: dict[str, Any] = {
        "n": len(won),
        "n_with_two_way_close_price": int(priced.sum()),
        "base_rate": round(float(np.mean(won)), 4),
        "coin": {"log_loss": round(math.log(2), 4), "brier": 0.25},
        "market_no_vig": {
            "log_loss": round(_log_loss(market[priced], won[priced]), 4),
            "brier": round(_brier(market[priced], won[priced]), 4),
        },
        "edge_sign_hit_rate": round(float(np.mean(side_a[signed] == (won[signed] > 0))), 4),
        "n_projection_off_line": int(signed.sum()),
    }
    for name, a in slopes.items():
        stats = 1.0 / (1.0 + np.exp(-a * edge / sd))
        value = np.array(
            [
                market_anchored_prob(float(s), float(m)) if p else np.nan
                for s, m, p in zip(stats, market, priced, strict=True)
            ]
        )
        # Value edge of the side the projection picks (board: sign-consistent by construction).
        side_edge = np.where(side_a, value - market, market - value)
        side_won = np.where(side_a, won, 1.0 - won)
        side_price = np.where(side_a, pa, pb).astype(float)
        block: dict[str, Any] = {
            "slope": round(float(a), 5),
            "stats_only": {
                "log_loss": round(_log_loss(stats, won), 4),
                "brier": round(_brier(stats, won), 4),
            },
            "value_vs_close": {
                "log_loss": round(_log_loss(value[priced], won[priced]), 4),
                "brier": round(_brier(value[priced], won[priced]), 4),
            },
        }
        rated = np.nan_to_num(side_edge, nan=-1.0)
        board_fire = np.array([fire(float(e)) for e in rated])
        for label, cut in (("fire_ge_2", FIRE_EDGE), ("lean", LEAN_EDGE)):
            hit = board_fire >= 2 if label == "fire_ge_2" else rated >= cut
            sel = priced & signed & hit
            n_sel = int(sel.sum())
            profit = [
                american_profit(float(p)) if w > 0 else -1.0
                for p, w in zip(side_price[sel], side_won[sel], strict=True)
            ]
            block[label] = {
                "edge_cut": cut,
                "n_games": n_sel,
                "share_of_priced_games": round(n_sel / max(int(priced.sum()), 1), 4),
                "hit_rate": round(float(np.mean(side_won[sel])), 4) if n_sel else None,
                "flat_stake_roi_at_close": round(float(np.mean(profit)), 4) if n_sel else None,
            }
        out[name] = block
    return out


def score_team_totals(sample: pd.DataFrame, slopes: dict[str, dict[str, float]]) -> dict[str, Any]:
    """FG team totals at the derived line (no sportsbook price): stats-only calibrated
    ``sigmoid(slope * x)`` vs a coin. ``slopes[name]`` maps side (home/away) to the analytic
    slope actually applied (``a * MC_TO_ANALYTIC_BETA``)."""
    won = sample["won"].to_numpy(dtype=float)
    x = sample["x"].to_numpy(dtype=float)
    out: dict[str, Any] = {
        "n_team_scores": len(won),
        "line": "derived: x.5 nearest the close-implied team score (not a sportsbook quote)",
        "base_rate_over": round(float(np.mean(won)), 4),
        "raw_normal_sign_hit_rate": round(float(np.mean((x > 0) == (won > 0))), 4),
        "coin": {"log_loss": round(math.log(2), 4), "brier": 0.25},
    }
    side = sample["side"].to_numpy()
    for name, by_side in slopes.items():
        a = np.where(side == "home", by_side["home"], by_side["away"])
        p = 1.0 / (1.0 + np.exp(-a * x))
        out[name] = {
            "slope_analytic": {k: round(v, 5) for k, v in by_side.items()},
            "log_loss": round(_log_loss(p, won), 4),
            "brier": round(_brier(p, won), 4),
            "n_abs_edge_vs_half_ge_0.02": int(np.sum(np.abs(p - 0.5) >= FIRE_EDGE)),
        }
    return out
