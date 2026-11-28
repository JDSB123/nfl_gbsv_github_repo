from __future__ import annotations

import pytest

from gbsv_nfl.models import total_recal as tr


def test_ignores_target_week_and_later() -> None:
    seed = [(2026, 5, 16, 32.0), (2026, 6, 16, 999.0), (2026, 7, 16, -999.0)]
    # only week 5 is strictly before week 6
    exp = 0.5 ** (1 / 8) * 32.0 / (0.5 ** (1 / 8) * 16 + 50)
    assert tr.offset(2026, 6, seed) == pytest.approx(exp)
    assert tr.offset(2026, 5, seed) == 0.0


def test_shrinks_toward_zero_and_decays() -> None:
    seed = [(2026, 1, 16, 32.0)]
    near = tr.offset(2026, 2, seed)
    far = tr.offset(2026, 12, seed)
    assert 0 < far < near < 2.0
    assert tr.offset(2026, 2, seed, shrink=0.0) == pytest.approx(2.0)


def test_season_boundary_uses_prior_season() -> None:
    seed = [(2025, 18, 16, -48.0)]
    assert tr.offset(2026, 1, seed) < 0
    assert tr.week_index(2026, 1) - tr.week_index(2025, 18) == 8


def test_seed_is_well_formed_and_bounded() -> None:
    keys = [(s, w) for s, w, _, _ in tr.RESIDUAL_SEED]
    assert len(keys) == len(set(keys))
    assert all(n > 0 for _, _, n, _ in tr.RESIDUAL_SEED)
    for season, week in ((2024, 1), (2025, 10), (2026, 7)):
        assert abs(tr.offset(season, week)) < 3.0


@pytest.mark.parametrize(
    ("season", "week", "expected"),
    # research A_H8_K50 offsets (seed from 2022; research used 2015+, so small early drift)
    [(2025, 1, 0.171), (2026, 1, -0.219), (2026, 6, -0.038)],
)
def test_research_parity(season: int, week: int, expected: float) -> None:
    assert tr.offset(season, week) == pytest.approx(expected, abs=0.01)
