from datetime import UTC, date, datetime

import pytest

from gbsv_nfl.canonical.clock import central_label, central_slate_date, to_central


def test_early_season_kickoff_renders_as_cdt() -> None:
    kickoff = datetime(2026, 10, 4, 17, 0, tzinfo=UTC)
    assert central_label(kickoff) == "2026-10-04 12:00 CDT"


def test_late_season_kickoff_renders_as_cst() -> None:
    kickoff = datetime(2026, 12, 20, 1, 0, tzinfo=UTC)
    assert central_label(kickoff) == "2026-12-19 19:00 CST"


def test_slate_date_rolls_back_for_post_midnight_utc_kickoff() -> None:
    # UTC date is the 20th; the Central slate belongs to the 19th.
    kickoff = datetime(2026, 12, 20, 1, 0, tzinfo=UTC)
    assert central_slate_date(kickoff) == date(2026, 12, 19)
    assert kickoff.date() == date(2026, 12, 20)


def test_naive_instant_is_rejected() -> None:
    with pytest.raises(ValueError):
        to_central(datetime(2026, 10, 4, 17, 0))
