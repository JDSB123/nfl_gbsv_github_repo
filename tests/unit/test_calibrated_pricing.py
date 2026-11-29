"""Board probabilities: walk-forward calibrated stats signal, anchored to the market."""

import math

import pytest

from gbsv_nfl.models import stats_joint_coefs
from gbsv_nfl.pipeline.board_preview_segments import calibrated_signal
from gbsv_nfl.pipeline.board_pricing import (
    calibrated_cover_probs,
    cover_probs,
    market_anchored_prob,
    platt_side_prob,
)

EDGES = [-14.0, -7.0, -3.5, -1.0, -0.5, 0.0, 0.5, 1.0, 3.5, 7.0, 14.0]
MARKETS = [0.2, 0.35, 0.48, 0.5, 0.52, 0.65, 0.8]


def test_platt_matches_fitted_coefficients() -> None:
    cal = stats_joint_coefs.CAL_COVER
    expected = 1 / (1 + math.exp(-(cal["a"] * 3.5 / cal["sd"])))
    assert platt_side_prob(3.5, cal) == pytest.approx(expected)
    assert platt_side_prob(0.0, cal) == 0.5


@pytest.mark.parametrize("cal", [stats_joint_coefs.CAL_COVER, stats_joint_coefs.CAL_OVER])
def test_calibrated_is_less_confident_than_raw_normal(cal: dict[str, float]) -> None:
    for e in EDGES:
        p, push, raw = calibrated_cover_probs(e, cal, None)
        assert (raw, push) == cover_probs(e, cal["sd"], None)
        assert abs(p - 0.5) <= abs(raw - 0.5) + 1e-12


@pytest.mark.usefixtures("pre_shrink_calibration")
@pytest.mark.parametrize("cal", [stats_joint_coefs.CAL_COVER, stats_joint_coefs.CAL_OVER])
def test_edge_sign_always_follows_projection(cal: dict[str, float]) -> None:
    for e in EDGES:
        for m in MARKETS:
            edge = market_anchored_prob(platt_side_prob(e, cal), m) - m
            if e > 0:
                assert edge > 0
            elif e < 0:
                assert edge < 0
            else:
                assert edge == pytest.approx(0.0, abs=1e-12)


def test_even_market_reproduces_calibration_and_no_market_falls_back() -> None:
    p = platt_side_prob(7.0, stats_joint_coefs.CAL_COVER)
    assert market_anchored_prob(p, 0.5) == pytest.approx(p)
    assert market_anchored_prob(p, None) == p


def test_no_skill_signal_returns_market_probability() -> None:
    # 1Q team totals were refit to slope 0 (no skill): the value probability is the
    # market's, so no edge can appear from flattening the raw probability.
    for raw in (0.1, 0.4, 0.6, 0.9):
        s = calibrated_signal("1q", "home_team_total", raw)
        assert s == pytest.approx(0.5)
        for m in MARKETS:
            assert market_anchored_prob(s, m) == pytest.approx(m)


def test_segment_signal_drops_intercept_but_keeps_slope_direction() -> None:
    assert calibrated_signal("1h", "total", 0.5) == pytest.approx(0.5)
    assert calibrated_signal("1h", "total", 0.7) > 0.5 > calibrated_signal("1h", "total", 0.3)


def test_mc_to_analytic_slope_transfer_matches_the_committed_measurement() -> None:
    import json
    from pathlib import Path

    from gbsv_nfl.pipeline.board_preview_segments import (
        MC_TO_ANALYTIC_BETA,
        SEGMENT_CALIBRATION,
        SEGMENT_MARKETS,
        _cal_key,
    )

    path = (
        Path(__file__).resolve().parents[2]
        / "scripts/research/segment_calibration_transfer_20261128/results.json"
    )
    rows = {(r["segment"], r["market"]): r for r in json.loads(path.read_text())["results"]}
    for seg, markets in SEGMENT_MARKETS.items():
        for name in markets:
            row = rows[(seg, name)]
            assert row["r2"] >= 0.99  # the linear transfer is justified
            assert MC_TO_ANALYTIC_BETA[(seg, name)] == row["beta"]
            a = SEGMENT_CALIBRATION[(seg, _cal_key(name))][0]
            # calibrated_signal applies exactly the transferred slope a * beta.
            p = 0.7
            expected = 1 / (1 + math.exp(-(a * row["beta"] * math.log(p / (1 - p)))))
            assert calibrated_signal(seg, name, p) == pytest.approx(expected)
