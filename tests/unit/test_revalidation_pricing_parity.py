"""Research metrics must price the same integer outcome as the production card."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from gbsv_nfl.models.normal_outcome import cover_probability, over_probability


def _research() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts/research/stats_reval_20261023/backtest.py"
    spec = importlib.util.spec_from_file_location("stats_reval_pricing_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("line", [-7.0, -3.5, 0.0, 3.0, 3.5, 20.0, 44.5])
def test_research_uses_production_conditional_probability(line: float) -> None:
    module = _research()
    probability = float(module.conditional_probabilities([4.2], 12.8, [line])[0])
    assert probability == pytest.approx(over_probability(4.2, 12.8, line).p_primary)
    assert probability == pytest.approx(cover_probability(4.2, 12.8, -line).p_primary)


def test_brier_uses_conditional_no_push_probability() -> None:
    module = _research()
    result = module.metrics(
        "margin", [4.2, 4.2], 12.8, [7, 3], 2.5, 13.0,
        line=np.array([3.0, 3.0]), naive_rate=0.5,
    )
    probability = cover_probability(4.2, 12.8, -3.0).p_primary
    assert result["vs_close"]["n"] == 1
    assert result["vs_close"]["brier"] == pytest.approx((probability - 1.0) ** 2)
    assert result["probability_method"] == "normal_residual_continuity_conditional_no_push_v1"


def test_missing_closing_lines_are_counted_not_priced() -> None:
    module = _research()
    result = module.metrics(
        "total", [44.2, 44.2], 12.8, [47, 45], 44.0, 13.0,
        line=np.array([44.5, np.nan]), naive_rate=0.5,
    )
    assert result["vs_close"]["n"] == 1
    assert result["vs_close"]["missing_line_count"] == 1


def test_half_point_matches_continuous_formula_but_whole_point_does_not() -> None:
    module = _research()
    continuous = module.phi((4.2 - np.array([3.0, 3.5])) / 12.8)
    actual = module.conditional_probabilities([4.2, 4.2], 12.8, [3.0, 3.5])
    assert actual[1] == pytest.approx(continuous[1])
    assert abs(float(actual[0] - continuous[0])) > 0.0001
