"""Leakage tests for extended training seasons (2015+)."""



from gbsv_nfl.models.baseline import DEFAULT_TRAIN_MIN_SEASON


def test_default_train_min_season_extended() -> None:
    """Verify DEFAULT_TRAIN_MIN_SEASON is set to 2015 or earlier."""
    assert DEFAULT_TRAIN_MIN_SEASON <= 2015, (
        f"DEFAULT_TRAIN_MIN_SEASON={DEFAULT_TRAIN_MIN_SEASON} should be 2015 or earlier "
        "to utilize full nflverse historical depth"
    )


def test_train_min_season_not_too_early() -> None:
    """Verify DEFAULT_TRAIN_MIN_SEASON respects nflverse data availability."""
    # nflverse pbp: 1999+
    # nflverse injuries: 2009+
    # Conservative lower bound considering injury data: 2009
    assert DEFAULT_TRAIN_MIN_SEASON >= 2009, (
        f"DEFAULT_TRAIN_MIN_SEASON={DEFAULT_TRAIN_MIN_SEASON} is before nflverse "
        f"injury data (2009+)"
    )


def test_extended_season_sample_size() -> None:
    """Verify extended seasons provide meaningful additional training data."""
    # 2022-2025: ~272*4 = ~1088 games
    # 2015-2021: ~256*7 = ~1792 additional games
    # Total: ~2880 games (substantial increase for model training)
    seasons_added = 2022 - DEFAULT_TRAIN_MIN_SEASON
    assert seasons_added >= 7, (
        f"Extended seasons should add at least 7 years (2015-2021); "
        f"current adds {seasons_added} years from {DEFAULT_TRAIN_MIN_SEASON}"
    )
