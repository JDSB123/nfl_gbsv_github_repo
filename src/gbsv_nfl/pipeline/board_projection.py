"""Single public projection contract for the board (scores, margin, spread, total).

Raw ensemble Monte Carlo score means drift 0.1-0.3 pts from the analytic margin/total.
The board publishes one coherent projection instead: scores derived from margin+total at
one precision, with ``home_spread = -(home - away)``. Pick sides stay vs the market line;
display/fire probabilities use the Normal projection (``board_pricing``). Platt values
are diagnostics only.
"""

from __future__ import annotations

from typing import Any

PUBLIC_SCORE_PRECISION = 1


def public_projection(ens: dict[str, Any]) -> dict[str, float] | None:
    """Coherent home/away scores, margin, total, and home_spread at one precision.

    Prefer analytic ``home_margin`` + ``total``. Fall back to score means only when those
    are missing. Always returns values that satisfy:
        home + away == total
        home - away == home_margin
        home_spread == -(home - away)
    """
    margin, total = ens.get("home_margin"), ens.get("total")
    if isinstance(margin, (int, float)) and isinstance(total, (int, float)):
        m = round(float(margin), PUBLIC_SCORE_PRECISION)
        t = round(float(total), PUBLIC_SCORE_PRECISION)
    else:
        hp, ap = ens.get("home_points"), ens.get("away_points")
        if not (isinstance(hp, (int, float)) and isinstance(ap, (int, float))):
            return None
        m = round(float(hp) - float(ap), PUBLIC_SCORE_PRECISION)
        t = round(float(hp) + float(ap), PUBLIC_SCORE_PRECISION)
    home = round((t + m) / 2.0, PUBLIC_SCORE_PRECISION)
    away = round(t - home, PUBLIC_SCORE_PRECISION)
    pub_m = round(home - away, PUBLIC_SCORE_PRECISION)
    return {
        "home_points": home,
        "away_points": away,
        "home_margin": pub_m,
        "total": round(home + away, PUBLIC_SCORE_PRECISION),
        "home_spread": round(-pub_m, PUBLIC_SCORE_PRECISION),
    }


def publish_public_projection(pred: dict[str, Any] | None) -> dict[str, Any] | None:
    """Overwrite public ensemble score fields; stash Monte Carlo means under diagnostics.

    Safe to call more than once. Does not change model math upstream — only the
    published board/prediction contract after residuals have been applied.
    """
    if not isinstance(pred, dict):
        return pred
    ens = pred.get("ensemble")
    if not isinstance(ens, dict):
        return pred
    proj = public_projection(ens)
    if proj is None:
        return pred
    diag = dict(ens.get("diagnostics") or {})
    # Preserve the first pre-publish Monte Carlo means (idempotent).
    # Only treat as MC when they predate a previous publish (no public_projection flag).
    if (
        "monte_carlo_home_points" not in diag
        and isinstance(ens.get("home_points"), (int, float))
        and not ens.get("public_projection")
    ):
        diag["monte_carlo_home_points"] = ens.get("home_points")
        diag["monte_carlo_away_points"] = ens.get("away_points")
        if isinstance(ens.get("home_margin"), (int, float)):
            diag["analytic_home_margin"] = ens.get("home_margin")
        if isinstance(ens.get("total"), (int, float)):
            diag["analytic_total"] = ens.get("total")
        if isinstance(ens.get("home_spread"), (int, float)):
            diag["analytic_home_spread"] = ens.get("home_spread")
    ens.update(proj)
    ens["public_projection"] = True
    ens["public_projection_precision"] = PUBLIC_SCORE_PRECISION
    if diag:
        ens["diagnostics"] = diag
    pred["ensemble"] = ens
    return pred
