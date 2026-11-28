"""Regressions from the 2026-10-18 reconciliation (docs/audits/reconciliation_2026-10-18.md)."""

from __future__ import annotations

from gbsv_nfl.evaluation.picks import _cell_projection_text
from gbsv_nfl.pipeline.board_preview_segments import coherent_points


def test_coherent_points_sum_to_total_and_margin() -> None:
    # WAS@SF 2026-10-18: MC means 30.4/19.2 (sum 49.6) vs analytic total 49.3.
    # Public contract rounds to one decimal and forces score/margin/total consistency.
    ens = {"home_points": 30.4, "away_points": 19.2, "home_margin": 11.24, "total": 49.3}
    h, a = coherent_points(ens)
    assert h is not None and a is not None
    assert h == 30.2 and a == 19.1
    assert abs((h + a) - 49.3) < 1e-9
    assert abs((h - a) - 11.1) < 1e-9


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


def test_moneyline_projection_shows_home_price_when_away_is_picked() -> None:
    from gbsv_nfl.evaluation.picks import _model_projection, _public_quote_context

    # NE@CHI 2026-10-18: the card picked NE (+121) but the text states CHI's win
    # probability, so it must show CHI's price, not the picked side's.
    row = {
        "market_quote_asof_utc": "2026-10-19T00:40:00+00:00",
        "side": "away",
        "selected_price": 121,
        "primary_price": -140,
        "p_model_home": 0.46,
    }
    diagnostics = {
        "games": [
            {
                "away_team_id": "NE",
                "home_team_id": "CHI",
                "cells": [
                    {
                        "segment": "FG",
                        "market": "moneyline",
                        "model": {
                            "available": True,
                            "kind": "classification",
                            "p_calibrated_at_artifact_line": 0.46,
                        },
                        "quote_context": _public_quote_context(row),
                    }
                ],
            }
        ]
    }
    (proj,) = _model_projection(diagnostics)["games"][0]["projections"]
    assert proj["market_price"] == -140
    assert proj["projection"] == "CHI win probability 46% (market price -140)"
