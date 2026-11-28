"""Transfer SEGMENT_CALIBRATION slopes from Monte Carlo to analytic segment probabilities.

SEGMENT_CALIBRATION was fitted on the Monte Carlo P(side | no push) (``_simulate`` +
``_cond``: bivariate Normal with SEGMENT_PARAMS, rounded and floored at 0). The board now
prices segments analytically (``cover_probs``, Normal with the same SDs). Over a grid of
realistic projections and lines this regresses logit(P_mc) on logit(P_analytic):

    logit(P_mc) ~= alpha + beta * logit(P_analytic)

so a fitted slope ``a`` on P_mc is ``a * beta`` on P_analytic; ``a * alpha + b`` is the
intercept the market-anchored combination drops. Writes results.json next to this file.

Run: uv run python scripts/research/segment_calibration_transfer_20261128/transfer.py
"""

from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

from gbsv_nfl.pipeline import board_preview_segments as seg_mod
from gbsv_nfl.pipeline.board_pricing import cover_probs

FG_SCORES = [(h, a) for h in (17, 20, 23, 26, 29) for a in (17, 20, 23, 26)]
LINE_OFFSETS = (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _half(x: float) -> float:
    return round(x * 2) / 2


def _pair(
    name: str, ph: float, pa: float, off: float, sig: dict[str, float], sims: list[tuple[int, int]]
) -> tuple[float, float] | None:
    """(analytic P, MC P) of side A for one projection and line offset."""
    if name == "spread":
        line = -_half(ph - pa) + off
        analytic, _ = cover_probs(ph - pa + line, sig["margin"], line)
        mc, _ = seg_mod._cond([h - a + line for h, a in sims])
    elif name == "total":
        line = _half(ph + pa) + off
        analytic, _ = cover_probs(ph + pa - line, sig["total"], line)
        mc, _ = seg_mod._cond([h + a - line for h, a in sims])
    elif name == "home_team_total":
        line = _half(ph) + off
        analytic, _ = cover_probs(ph - line, sig["team"], line)
        mc, _ = seg_mod._cond([h - line for h, _a in sims])
    elif name == "away_team_total":
        line = _half(pa) + off
        analytic, _ = cover_probs(pa - line, sig["team"], line)
        mc, _ = seg_mod._cond([a - line for _h, a in sims])
    else:  # moneyline: one point per projection
        if off != LINE_OFFSETS[4]:
            return None
        analytic, _ = cover_probs(ph - pa, sig["margin"], 0.0)
        mc, _ = seg_mod._cond([h - a for h, a in sims])
    return analytic, mc


def _fit(seg: str, name: str) -> dict[str, float | int | str]:
    kh, ka, *_ = seg_mod.SEGMENT_PARAMS[seg]
    sig = seg_mod._sigmas(seg)
    xs: list[float] = []
    ys: list[float] = []
    for home, away in FG_SCORES:
        sims = seg_mod._simulate(f"g{home}{away}", home, away, seg)
        for off in LINE_OFFSETS:
            pair = _pair(name, kh * home, ka * away, off, sig, sims)
            if pair is not None and all(0.02 < p < 0.98 for p in pair):
                xs.append(_logit(pair[0]))
                ys.append(_logit(pair[1]))
    mx, my = st.fmean(xs), st.fmean(ys)
    beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )
    alpha = my - beta * mx
    sse = sum((y - (alpha + beta * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    r2 = 1 - sse / sum((y - my) ** 2 for y in ys)
    fitted = seg_mod.SEGMENT_CALIBRATION[(seg, seg_mod._cal_key(name))][0]
    return {
        "segment": seg,
        "market": name,
        "n": len(xs),
        "beta": round(beta, 4),
        "alpha": round(alpha, 4),
        "r2": round(r2, 4),
        "fitted_slope_mc": fitted,
        "transferred_slope_analytic": round(fitted * beta, 4),
    }


def main() -> None:
    results = [
        _fit(seg, name)
        for seg in ("1h", "1q", "fg")
        for name in seg_mod.SEGMENT_MARKETS[seg]
    ]
    for r in results:
        print(
            f"{r['segment']:3} {r['market']:16} n={r['n']:3} beta={r['beta']:7.4f} "
            f"alpha={r['alpha']:+7.4f} R2={r['r2']:.4f} a*beta={r['transferred_slope_analytic']}"
        )
    payload = {
        "method": "OLS of logit(P_mc) on logit(P_analytic); 20 FG score pairs x 8 lines",
        "n_sims": seg_mod.N_SIMS,
        "results": results,
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
