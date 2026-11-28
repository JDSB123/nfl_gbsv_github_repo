"""Walk-forward totals recalibration (league scoring drift) on top of the qb_value_v1 total.

The static totals stack (TOTAL_V3 + qb_value_v1, fit 2015-2022) ran above actual totals on
2023-2025 (+0.44 pts mean; +1.17 in 2023). This layer adds an exponentially weighted mean of
the model's own past residuals (actual total - pre-recal model total), using only games from
weeks strictly before the target week, shrunk toward 0 with ``SHRINK_GAMES`` pseudo-games:

    offset(t) = sum_w a_w * S_w / (sum_w a_w * N_w + SHRINK_GAMES),  a_w = 0.5 ** ((t - w) / H)

where S_w / N_w are the residual sum / game count of week index w = (season - 2015) * 25 + week.
Targets are actual final scores only; market lines are never inputs.

Research: /workspace/edge_push (recal.py, recal_test.py). Pre-registered grid (16 EW offsets x
halflife/shrink + 3 rolling OLS), tuned on 2018-2022 walk-forward MAE (10.714 -> 10.697), tested
once on 2023-2025: MAE 10.336 -> 10.312, mean bias vs actual +0.443 -> +0.061.
Per season: 2023 10.625 -> 10.527, 2024 9.725 -> 9.732, 2025 10.657 -> 10.677; 2026 wk1-5 flat.

``RESIDUAL_SEED`` holds weekly residual aggregates (season, week, n, sum) from the research
parity reconstruction of this exact total (2023-25 MAE 10.336 vs documented 10.330). Weeks after
the seed's last week contribute nothing until the seed is refreshed (stale, never leaky).
"""

from __future__ import annotations

from collections.abc import Iterable

TOTAL_RECAL_ID = "total_recal_ew_v1"
# These residuals came from the former surname-based QB feature reconstruction.
# Corrected identity inputs require their own residual seed before this layer applies.
RESIDUAL_SEED_IDENTITY_VERSION = "surname_v1"
HALFLIFE_WEEKS = 8.0
SHRINK_GAMES = 50.0
WEEK_STRIDE = 25
BASE_SEASON = 2015

# (season, week, games, sum of residuals actual - pre-recal model total)
RESIDUAL_SEED: tuple[tuple[int, int, int, float], ...] = (
    (2022, 1, 16, -63.8937),
    (2022, 2, 16, -34.7680),
    (2022, 3, 16, -84.7166),
    (2022, 4, 16, 52.0672),
    (2022, 5, 16, -43.4135),
    (2022, 6, 14, -65.2881),
    (2022, 7, 14, -7.9743),
    (2022, 8, 15, 23.1086),
    (2022, 9, 13, -45.7770),
    (2022, 10, 14, 2.1638),
    (2022, 11, 14, -42.4926),
    (2022, 12, 16, -2.5412),
    (2022, 13, 15, -30.5806),
    (2022, 14, 13, 6.3532),
    (2022, 15, 16, 3.0077),
    (2022, 16, 16, -39.0025),
    (2022, 17, 15, -2.1957),
    (2022, 18, 16, -25.3177),
    (2022, 19, 6, 54.6642),
    (2022, 20, 4, -37.1971),
    (2022, 21, 2, -18.3858),
    (2022, 22, 1, 22.1969),
    (2023, 1, 16, -58.1721),
    (2023, 2, 16, 85.6992),
    (2023, 3, 16, -22.4139),
    (2023, 4, 16, -17.2794),
    (2023, 5, 14, -9.5083),
    (2023, 6, 15, -136.5981),
    (2023, 7, 13, -21.7699),
    (2023, 8, 16, -5.5344),
    (2023, 9, 14, -37.7613),
    (2023, 10, 14, 22.6789),
    (2023, 11, 14, -48.1377),
    (2023, 12, 16, -53.4037),
    (2023, 13, 13, 42.3069),
    (2023, 14, 15, -38.7383),
    (2023, 15, 16, -3.1591),
    (2023, 16, 16, 58.0822),
    (2023, 17, 16, 11.7139),
    (2023, 18, 16, -108.2470),
    (2023, 19, 6, 19.9395),
    (2023, 20, 4, -2.4053),
    (2023, 21, 2, -8.1487),
    (2023, 22, 1, -3.3745),
    (2024, 1, 16, 8.1786),
    (2024, 2, 16, -86.3794),
    (2024, 3, 16, -61.0095),
    (2024, 4, 16, -3.3211),
    (2024, 5, 14, 41.0782),
    (2024, 6, 14, 51.1808),
    (2024, 7, 15, -22.5825),
    (2024, 8, 16, 46.3475),
    (2024, 9, 15, -13.5364),
    (2024, 10, 14, -78.7429),
    (2024, 11, 14, 9.2179),
    (2024, 12, 13, 25.6264),
    (2024, 13, 16, 25.1180),
    (2024, 14, 13, 12.5365),
    (2024, 15, 16, -26.7072),
    (2024, 16, 16, 31.6131),
    (2024, 17, 16, -24.3947),
    (2024, 18, 16, 54.0667),
    (2024, 19, 6, -57.2950),
    (2024, 20, 4, 16.9067),
    (2024, 21, 2, 40.5168),
    (2024, 22, 1, 12.3976),
    (2025, 1, 16, -74.2893),
    (2025, 2, 16, 56.5760),
    (2025, 3, 16, 2.9586),
    (2025, 4, 16, 32.4366),
    (2025, 5, 14, 44.2151),
    (2025, 6, 15, -66.7594),
    (2025, 7, 15, -19.2343),
    (2025, 8, 13, 45.1148),
    (2025, 9, 14, 26.7819),
    (2025, 10, 14, 2.6287),
    (2025, 11, 15, -31.9977),
    (2025, 12, 14, -46.1550),
    (2025, 13, 16, -48.1290),
    (2025, 14, 14, 56.5007),
    (2025, 15, 16, 55.7807),
    (2025, 16, 16, 45.3524),
    (2025, 17, 16, -10.8448),
    (2025, 18, 16, -77.6849),
    (2025, 19, 6, -14.6470),
    (2025, 20, 4, -3.1022),
    (2025, 21, 2, -15.7126),
    (2025, 22, 1, -5.4521),
    (2026, 1, 16, 45.4083),
    (2026, 2, 16, -98.6693),
    (2026, 3, 16, 14.1787),
    (2026, 4, 16, 18.9278),
    (2026, 5, 15, 29.4120),
    (2026, 6, 1, -14.2445),
)


def week_index(season: int, week: int) -> int:
    return (season - BASE_SEASON) * WEEK_STRIDE + week


def offset(
    season: int,
    week: int,
    residuals: Iterable[tuple[int, int, int, float]] = RESIDUAL_SEED,
    *,
    halflife: float = HALFLIFE_WEEKS,
    shrink: float = SHRINK_GAMES,
    identity_version: str | None = None,
    residual_identity_version: str = RESIDUAL_SEED_IDENTITY_VERSION,
) -> float:
    """Recalibration offset (points) for a game in ``season``/``week``.

    Only residual weeks strictly before the target week are used (no same-week leakage).
    A caller declaring its identity policy may only use a seed from the same policy.
    """
    if identity_version is not None and identity_version != residual_identity_version:
        return 0.0
    now = week_index(season, week)
    num = den = 0.0
    for s, w, n, total in residuals:
        idx = week_index(s, w)
        if idx >= now or n <= 0:
            continue
        a = 0.5 ** ((now - idx) / halflife)
        num += a * total
        den += a * n
    return num / (den + shrink)
