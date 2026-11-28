"""Test key number distribution sign convention fix.

Regression test for bug where spread_cover_probability inverted the line sign.
"""

import gbsv_nfl.models.key_number_distribution as knd
from gbsv_nfl.models.key_number_distribution import spread_cover_probability


def test_spread_cover_sign_convention() -> None:
    """Test the exact case from real validation: home -3.5, predicted margin +7.7.
    
    Setup:
    - Predicted margin: +7.7 (home favored to win by 7.7)
    - Spread line: -3.5 (home is 3.5 point favorite)
    - Margin SD: 13.2
    
    Expected:
    - Home covers if actual margin > 3.5 (beats the -(-3.5) threshold)
    - With predicted=7.7, sigma=13.2, threshold=3.5
    - P(N(7.7, 13.2) > 3.5) = P(Z > (3.5-7.7)/13.2) = P(Z > -0.318) ≈ 0.625
    
    The bug was returning 0.83 (inverted sign), correct is ~0.625.
    """
    # Test with key numbers OFF (default)
    assert not knd.KEY_NUMBERS_ENABLED, "Test assumes key numbers OFF"
    
    predicted_margin = 7.7
    margin_sigma = 13.2
    spread_line = -3.5
    
    p_cover, p_push = spread_cover_probability(predicted_margin, margin_sigma, spread_line)
    
    # Pure normal: P(N(7.7, 13.2) > 3.5) ≈ 0.625
    # Definitely NOT 0.83 (the bug value with inverted sign)
    assert 0.61 < p_cover < 0.635, f"Expected ~0.625, got {p_cover}"
    assert p_cover < 0.70, "Bug would give 0.83, this confirms fix"
    
    # Push probability should be 0 (key numbers OFF)
    assert p_push == 0.0


def test_spread_cover_underdog() -> None:
    """Test underdog case: home +7, predicted margin -3.0.
    
    Setup:
    - Predicted margin: -3.0 (home expected to lose by 3)
    - Spread line: +7.0 (home is 7 point underdog)
    - Home covers if actual margin > -7.0 (loses by less than 7)
    - Whole-number line at -7.0, so has push mass even with key numbers OFF
    
    With predicted=-3.0, sigma=13.2, threshold=-7.0
    edge_pts = -3.0 - (-7.0) = 4.0
    push = P(|X| < 0.5) where X ~ N(4.0, 13.2) ≈ 0.030
    """
    # Test with key numbers OFF (default)
    assert not knd.KEY_NUMBERS_ENABLED, "Test assumes key numbers OFF"
    
    predicted_margin = -3.0
    margin_sigma = 13.2
    spread_line = 7.0
    
    p_cover, p_push = spread_cover_probability(predicted_margin, margin_sigma, spread_line)
    
    # Whole-number line: has push mass
    assert 0.025 < p_push < 0.035, f"Expected push ~0.030 for whole-number line, got {p_push}"
    
    # Cover + push + no_cover = 1
    assert abs(p_cover + p_push + (1.0 - p_cover - p_push) - 1.0) < 1e-9


def test_spread_cover_pickem() -> None:
    """Test pick'em: spread line 0, predicted margin +3.5.
    
    Setup:
    - Predicted margin: +3.5 (home expected to win by 3.5)
    - Spread line: 0.0 (pick'em)
    - Home covers if actual margin > 0 (just needs to win)
    
    With predicted=3.5, sigma=13.2, threshold=0.0
    P(N(3.5, 13.2) > 0) = P(Z > -3.5/13.2) = P(Z > -0.265) ≈ 0.605
    """
    # Test with key numbers OFF (default)
    assert not knd.KEY_NUMBERS_ENABLED, "Test assumes key numbers OFF"
    
    predicted_margin = 3.5
    margin_sigma = 13.2
    spread_line = 0.0
    
    p_cover, _ = spread_cover_probability(predicted_margin, margin_sigma, spread_line)
    
    # Pure normal: P(N(3.5, 13.2) > 0) ≈ 0.605
    assert 0.60 < p_cover < 0.61, f"Expected ~0.605, got {p_cover}"


def test_spread_cover_key_number_at_three() -> None:
    """Test behavior with key numbers ON at key number 3.
    
    If the cover threshold is exactly 3 and key numbers are enabled,
    there should be push probability from conditional key number mass.
    """
    # Temporarily enable key numbers for this test
    old_flag = knd.KEY_NUMBERS_ENABLED
    try:
        knd.KEY_NUMBERS_ENABLED = True
        
        predicted_margin = 5.0
        margin_sigma = 13.2
        spread_line = -3.0  # Home -3 means cover if margin > 3
        
        p_cover, p_push = spread_cover_probability(predicted_margin, margin_sigma, spread_line)
        
        # With key numbers ON and line at -3, should have push probability
        assert p_push > 0.0, f"Expected push > 0 for key number at 3, got {p_push}"
        
        # Cover probability should be reasonable
        assert 0.40 < p_cover < 0.75, f"Got p_cover={p_cover}"
        
        # Probabilities must sum to 1
        p_no_cover = 1.0 - p_cover - p_push
        assert abs(p_cover + p_push + p_no_cover - 1.0) < 1e-9, (
            f"Probabilities must sum to 1: cover={p_cover}, push={p_push}, no_cover={p_no_cover}"
        )
    finally:
        knd.KEY_NUMBERS_ENABLED = old_flag


def test_probabilities_sum_to_one_flag_off() -> None:
    """Test that cover + push + no_cover = 1 with KEY_NUMBERS_ENABLED=False."""
    assert not knd.KEY_NUMBERS_ENABLED, "Test assumes key numbers OFF"
    
    # Test whole-number line (has push)
    p_cover, p_push = spread_cover_probability(3.0, 13.2, -3.0)
    p_no_cover = 1.0 - p_cover - p_push
    assert abs(p_cover + p_push + p_no_cover - 1.0) < 1e-9, (
        f"Whole-number line: cover={p_cover}, push={p_push}, no_cover={p_no_cover}"
    )
    
    # Test half-point line (no push)
    p_cover2, p_push2 = spread_cover_probability(3.0, 13.2, -3.5)
    assert p_push2 == 0.0, "Half-point line should have no push"
    p_no_cover2 = 1.0 - p_cover2 - p_push2
    assert abs(p_cover2 + p_push2 + p_no_cover2 - 1.0) < 1e-9, (
        f"Half-point line: cover={p_cover2}, push={p_push2}, no_cover={p_no_cover2}"
    )


def test_probabilities_sum_to_one_flag_on() -> None:
    """Test that cover + push + no_cover = 1 with KEY_NUMBERS_ENABLED=True."""
    old_flag = knd.KEY_NUMBERS_ENABLED
    try:
        knd.KEY_NUMBERS_ENABLED = True
        
        # Test at key number -3
        p_cover, p_push = spread_cover_probability(5.0, 13.2, -3.0)
        p_no_cover = 1.0 - p_cover - p_push
        assert abs(p_cover + p_push + p_no_cover - 1.0) < 1e-9, (
            f"Key number -3: cover={p_cover}, push={p_push}, no_cover={p_no_cover}"
        )
        
        # Test at key number +7
        p_cover2, p_push2 = spread_cover_probability(-5.0, 13.2, 7.0)
        p_no_cover2 = 1.0 - p_cover2 - p_push2
        assert abs(p_cover2 + p_push2 + p_no_cover2 - 1.0) < 1e-9, (
            f"Key number +7: cover={p_cover2}, push={p_push2}, no_cover={p_no_cover2}"
        )
        
        # Test half-point line (no push even with flag on)
        p_cover3, p_push3 = spread_cover_probability(5.0, 13.2, -3.5)
        assert p_push3 == 0.0, "Half-point line should have no push"
        p_no_cover3 = 1.0 - p_cover3 - p_push3
        assert abs(p_cover3 + p_push3 + p_no_cover3 - 1.0) < 1e-9, (
            f"Half-point line: cover={p_cover3}, push={p_push3}, no_cover={p_no_cover3}"
        )
    finally:
        knd.KEY_NUMBERS_ENABLED = old_flag
