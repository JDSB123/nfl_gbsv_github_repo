"""Regressions from the 2026-10-18 reconciliation (docs/audits/reconciliation_2026-10-18.md)."""

from __future__ import annotations

from gbsv_nfl.evaluation.picks import _cell_projection_text
from gbsv_nfl.pipeline.board_preview_segments import coherent_points


def test_coherent_points_sum_to_total_and_margin() -> None:
    # WAS@SF 2026-10-18: MC means 30.4/19.2 (sum 49.6) vs analytic total 49.3.
    ens = {"home_points": 30.4, "away_points": 19.2, "home_margin": 11.24, "total": 49.3}
    h, a = coherent_points(ens)
    assert h is not None and a is not None
    assert abs((h + a) - 49.3) < 1e-9
    assert abs((h - a) - 11.24) < 1e-9


def test_coherent_points_falls_back_to_mc_means() -> None:
    assert coherent_points({"home_points": 24.0, "away_points": 20.0}) == (24.0, 20.0)
    assert coherent_points({}) == (None, None)


def test_moneyline_projection_never_shows_decimal_as_line() -> None:
    text = _cell_projection_text(
        market="moneyline",
        kind="classification",
        mu=None,
        prob=0.506,
        line=None,
        away_team="DAL",
        home_team="GB",
        price=-111,
    )
    assert text == "GB win probability 51% (market price -111)"
    assert "market line" not in text
