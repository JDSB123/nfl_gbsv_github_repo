"""Unanchored regression mus shrink toward the training mean (no market inputs)."""

from gbsv_nfl.models.baseline import calibrate_unanchored_regression_mu


def test_spread_mu_shrinks_hard_toward_train_mean() -> None:
    # Production-like: raw margin 7.5 vs train mean ~1.87
    calibrated = calibrate_unanchored_regression_mu(
        7.519, train_mean=1.872, kind="spread"
    )
    assert calibrated < 4.0
    assert calibrated > train_mean if (train_mean := 1.872) else False
    assert abs(calibrated - (0.70 * 1.872 + 0.30 * 7.519)) < 1e-9


def test_total_mu_shrinks_mildly_toward_train_mean() -> None:
    calibrated = calibrate_unanchored_regression_mu(
        47.46, train_mean=45.68, kind="total"
    )
    expected = 0.40 * 45.68 + 0.60 * 47.46
    assert abs(calibrated - expected) < 1e-9
    # Still near the raw value; does not invent a 54.5 market total.
    assert 45.68 < calibrated < 47.46
